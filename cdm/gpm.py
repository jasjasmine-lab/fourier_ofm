# 导入必要的库和模块
import re
import torch
import timm

import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm
from scipy.ndimage import gaussian_filter
# 导入工具函数：异常图计算、日志记录等
from utils.util import cal_anomaly_map, log_local, create_logger
from utils.eval_helper import dump, log_metrics, merge_together, performances, save_metrics
# 导入参数控制相关函数
from cdm.param import no_trained_para, control_trained_para, contains_any, sub_
# 导入多头注意力机制
from cdm.mha import MultiheadAttention
# 导入傅里叶变换相关的库
import numpy.fft as np_fft  # NumPy的FFT实现
import torch.fft as torch_fft  # PyTorch的FFT实现
import os
import math

# 导入稳定扩散异常检测网络基类
from cdm.sd_amn import SD_AMN

def build_fourier_orthogonal_basis(selected_freq_indices, n_samples, device):
    """
    构建傅立叶正交基矩阵
    
    Args:
        selected_freq_indices: 选中的频率索引 [r]
        n_samples: 样本数量 (时域长度)
        device: 设备
    
    Returns:
        fourier_basis: 傅立叶正交基矩阵 [n_samples, 2*r]
    """
    r = len(selected_freq_indices)
    if r == 0:
        return torch.empty(n_samples, 0, device=device)
    
    # 时间索引
    t = torch.arange(n_samples, dtype=torch.float32, device=device)
    
    # 构建基函数矩阵
    basis_vectors = []
    
    for freq_idx in selected_freq_indices:
        if freq_idx == 0:
            # DC分量 (k=0)
            dc_basis = torch.ones(n_samples, device=device) / math.sqrt(n_samples)
            basis_vectors.append(dc_basis)
        elif freq_idx == n_samples // 2 and n_samples % 2 == 0:
            # Nyquist频率 (k=N/2, 仅当N为偶数)
            nyquist_basis = torch.cos(math.pi * t) / math.sqrt(n_samples / 2)
            basis_vectors.append(nyquist_basis)
        else:
            # 一般频率分量：添加余弦和正弦分量
            cos_basis = torch.cos(2 * math.pi * freq_idx * t / n_samples) / math.sqrt(n_samples / 2)
            sin_basis = torch.sin(2 * math.pi * freq_idx * t / n_samples) / math.sqrt(n_samples / 2)
            basis_vectors.append(cos_basis)
            basis_vectors.append(sin_basis)
    
    # 堆叠为矩阵
    fourier_basis = torch.stack(basis_vectors, dim=1)  # [n_samples, num_basis]
    
    return fourier_basis
from ldm.util import log_txt_as_img, exists, instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler
from cdm.vit import *


class CDAD(SD_AMN):
    """
    CDAD类：实现了GPM（Gaussian Projection Matrix）和iSVD（incremental Singular Value Decomposition）算法
    用于异常检测任务，继承自SD_AMN（Stable Diffusion Anomaly Network）
    """

    def __init__(self, *args, **kwargs):
        """初始化CDAD模型"""
        super().__init__(*args, **kwargs)
        self.project = {}  # 存储投影矩阵的字典
        self.act = {}      # 存储激活值的字典
        self.fourier_frequency_component_allocated = {}
        # 预留扩展空间 

    def get_activation(self, name):
        """获取激活值的钩子函数
        
        Args:
            name: 模块名称，用于标识不同的层
            
        Returns:
            hook: 前向传播钩子函数
        """
        def hook(model, input, output):
            """前向传播钩子函数，用于捕获中间层的激活值"""
            # 处理线性层和多头注意力层
            if (isinstance(model, nn.Linear)
                    or isinstance(model, nn.modules.linear.NonDynamicallyQuantizableLinear)
                    or isinstance(model, MultiheadAttention)):

                input_channel = input[0].shape[-1]  # 获取输入通道数

                # 将输入重塑为矩阵形式并转置，然后移到CPU
                mat = input[0].reshape(-1, input_channel).t().cpu()

                # 累积激活值矩阵
                if name in self.act.keys():
                    self.act[name] = torch.cat([self.act[name], mat], dim=1)
                else:
                    self.act[name] = mat

            # 处理卷积层
            elif isinstance(model, nn.Conv2d):
                batch_size, input_channel, input_map_size, _ = input[0].shape
                padding = model.padding[0]      # 填充大小
                kernel_size = model.kernel_size[0]  # 卷积核大小
                stride = model.stride[0]        # 步长

                # 使用unfold操作将卷积输入展开为矩阵形式
                mat = F.unfold(input[0], kernel_size=kernel_size, stride=stride, padding=padding).transpose(0, 1).reshape(kernel_size*kernel_size*input_channel, -1).detach().cpu()

                # 累积激活值矩阵
                if name in self.act.keys():
                    self.act[name] = torch.cat([self.act[name], mat], dim=1)
                else:
                    self.act[name] = mat

        return hook

    @torch.no_grad()
    def test_step(self, batch, batch_idx):
        """测试步骤
        
        Args:
            batch: 输入批次数据
            batch_idx: 批次索引
        """
        # 每10个批次记录一次测试图像
        if batch_idx % 10 == 0:
            _ = self.log_images_test(batch)

    @torch.no_grad()
    def on_test_batch_end(self, outputs, batch, batch_idx, dataloader_idx):
        """测试批次结束时的处理
        
        Args:
            outputs: 模型输出
            batch: 输入批次
            batch_idx: 批次索引
            dataloader_idx: 数据加载器索引
        """
        # 每10个批次进行一次SVD分解
        # 每10个批次执行一次激活值矩阵的降维处理，避免内存溢出
        if batch_idx % 10 == 0:
            # 遍历所有层的激活值矩阵
            for name, act in self.act.items():
                """
                对激活值矩阵进行傅立叶变换降维处理
                
                算法原理：
                1. 使用实数FFT将激活值矩阵变换到频域
                2. 计算功率谱并按功率大小排序
                3. 选择累积方差贡献率达到99.9%的频率分量
                4. 构建对应的傅立叶正交基作为降维后的特征表示
                
                相比SVD方法，傅立叶变换具有更高的计算效率和数值稳定性
                """
                # 使用傅立叶变换方法替代SVD进行特征降维，提高计算效率
                # 1. 实数FFT变换，更高效
                act_fft = torch.fft.rfft(act.cuda(), dim=1)  # torch.Tensor: [feature_dim, freq_bins]
                
                # 2. 计算功率谱（幅度的平方）
                power_spectrum = torch.abs(act_fft)**2  # torch.Tensor: [feature_dim, freq_bins], 功率谱
                
                # 3. 计算总方差和方差贡献率
                fval_total = power_spectrum.sum()  # torch.Tensor: 标量，总方差
                freq_power = power_spectrum.sum(dim=0)  # torch.Tensor: [freq_bins], 每个频率的总功率
                freq_variance_ratio = freq_power / fval_total  # torch.Tensor: [freq_bins], 各频率方差比例
                
                # 4. 按功率大小从高到低排序
                sorted_indices = torch.argsort(freq_power, descending=True)  # 获取功率从高到低的排序索引
                sorted_variance_ratio = freq_variance_ratio[sorted_indices]  # 排序后的方差比例
                
                # 5. 选择累积方差贡献率达到99.9%的频率分量数量
                cumsum_ratio = torch.cumsum(sorted_variance_ratio, dim=0)  # 累积方差比例
                r = max(torch.sum(cumsum_ratio < 0.999), 1)  # int: 保留的频率分量数量，至少为1
                
                # 6. 对保留的频率分量进行傅立叶逆变换重构信号
                if r > 0:
                    selected_freq_indices = sorted_indices[:r]  # 选中的频率索引
                    
                    # 创建保留频率分量的FFT系数矩阵
                    reconstructed_fft = torch.zeros_like(act_fft)  # torch.Tensor: [feature_dim, freq_bins]
                    reconstructed_fft[:, selected_freq_indices] = act_fft[:, selected_freq_indices]
                    
                    # 对保留的频率分量进行傅立叶逆变换，重构原始信号的近似表示
                    reconstructed_act = torch.fft.irfft(reconstructed_fft, n=act.shape[1], dim=1)  # torch.Tensor: [feature_dim, n_samples]
                    self.act[name] = reconstructed_act.cpu()  # torch.Tensor: [feature_dim, n_samples]
                else:
                    # 如果r=0，保留原始激活值的均值作为重构信号
                    mean_act = torch.mean(act, dim=1, keepdim=True).expand_as(act)  # torch.Tensor: [feature_dim, n_samples]
                    self.act[name] = mean_act.cpu()  # torch.Tensor: [feature_dim, n_samples]

    @torch.no_grad()
    def on_test_end(self):
        
        # 遍历所有层的激活值矩阵，进行增量SVD更新
        for name, act in self.act.items():
            # 如果是第一次处理该层，直接保存激活值作为初始投影矩阵
            if not name in self.project.keys():
                self.project[name] = act.cuda()  # torch.Tensor: [feature_dim, n_components]
            else:
                """
                
                
                数学表示：
                设已有投影矩阵为P，新数据为A
                残差 R = A - P * P^T * A
                对R进行SVD: R = U * S * V^T
                选择前k个重要成分扩展P: P_new = [P, U[:,:k]]
                """
                
                
                

                # 计算残差：当前激活值减去在已有投影空间上的正交投影
                # P @ P^T @ A 表示A在投影空间P上的投影
                # A - P @ P^T @ A 表示A在P的正交补空间上的分量（残差）
                act_hat = act.cuda() - self.project[name] @ self.project[name].t() @ act.cuda()
                # torch.Tensor: [feature_dim, n_samples], 残差矩阵

                act_hat_fft = torch.fft.rfft(act_hat, dim=1)  # 实数FFT，更高效
                
                # 计算功率谱（幅度的平方）- 修复复数计算错误
                power_spectrum = torch.abs(act_hat_fft)**2  # torch.Tensor: [feature_dim, freq_bins], 功率谱
                
                # 按功率大小从高到低排序
                # 计算每个频率分量的总功率
                freq_power = power_spectrum.sum(dim=0)  # torch.Tensor: [freq_bins], 每个频率的总功率
                sorted_indices = torch.argsort(freq_power, descending=True)  # 获取功率从高到低的排序索引
                
                # 对FFT结果按功率排序
                act_hat_fft_sorted = act_hat_fft[:, sorted_indices]  # 按功率从高到低重新排列频率分量
                power_spectrum_sorted = power_spectrum[:, sorted_indices]  # 对应的功率谱也重新排列
                
                fval_hat = power_spectrum_sorted.sum()  # torch.Tensor: 标量，残差的总方差
                fval_ratio = power_spectrum_sorted / fval_hat  # torch.Tensor: [feature_dim, freq_bins], 残差各成分占总方差的比例

                # 计算已有投影空间解释的方差比例
                accumulated_fval = (fval_total - fval_hat) / fval_total  # float: 已解释方差比例
                
                # 计算每个频率分量的总方差贡献（按功率排序后）
                freq_variance_contribution = power_spectrum_sorted.sum(dim=0) / fval_hat  # torch.Tensor: [freq_bins]
                
                # 贪心选择需要保留的频率分量数量（基于排序后的功率）
                r = 0  # int: 需要保留的频率分量数量
                for ii in range(freq_variance_contribution.shape[0]):
                    # 如果已解释方差比例小于阈值0.6，继续添加新成分
                    if accumulated_fval < 0.6:  # 当前使用的宽松阈值
                        accumulated_fval += freq_variance_contribution[ii]  # 累加当前频率分量的方差贡献
                        r += 1  # 增加保留成分计数
                    else:
                        break  # 达到阈值，停止添加

                # 完整的替换代码 
                if r > 0: 
                    # 提取频率信息 
                    selected_freq_indices = sorted_indices[:r] 
                    n_samples = act_hat.shape[1] 
                    
                    # 构建傅立叶正交基 
                    fourier_basis = build_fourier_orthogonal_basis( 
                        selected_freq_indices, n_samples, act_hat.device 
                    ) 
                    
                    # 添加到投影矩阵 
                    self.project[name] = torch.cat([ 
                        self.project[name], 
                        fourier_basis.T 
                    ], dim=1) 
                    
                    print(f"添加了 {fourier_basis.shape[1]} 个傅立叶基函数")
                # 如果r=0，不添加任何新成分
                # torch.Tensor: [feature_dim, old_components + r], 更新后的投影矩阵

        # 将最终的投影矩阵保存到磁盘文件，用于后续的异常检测推理
        # 文件路径格式：project/{实验名称}.pt
        torch.save(self.project, f"project/{self.log_name}.pt")  # Dict[str, torch.Tensor]: 各层投影矩阵字典

        # 移除所有钩子函数
        for value in self.hook_handle.values():
            value.remove()

        # 更新任务ID和重置检查点
        self.task_id += 1
        self.max_check = 0.0

    @torch.no_grad()
    def on_test_start(self):
        """测试开始时的初始化
        
        该方法在测试开始时被调用，用于：
        1. 初始化钩子句柄字典
        2. 清空并重新初始化激活值字典
        3. 为UNet和控制模型的指定层注册前向钩子
        """

        self.hook_handle = {}  # 初始化钩子句柄字典
        del self.act           # 删除旧的激活值字典
        self.act = {}          # 重新初始化激活值字典
        
        # 为UNet扩散模型的指定层注册前向钩子
        for name, module in self.model.diffusion_model.named_modules():
            if name in self.unet_train_param_name:
                self.hook_handle[name] = module.register_forward_hook(self.get_activation(name))

        # 为控制模型的指定层注册前向钩子
        for name, module in self.control_model.named_modules():
            if name in self.control_train_param_name:
                self.hook_handle[name] = module.register_forward_hook(self.get_activation(name))


