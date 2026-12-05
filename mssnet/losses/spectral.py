import torch
import torch.nn as nn
import torch.nn.functional as F

class SpectralSpatialLaplacianLoss(nn.Module):
    """
    全维感知损失函数：
    结合 Charbonnier Loss、空间梯度(X, Y)、光谱梯度(Z) 以及 Laplacian 高频边缘约束。
    专门针对高光谱压缩成像设计，极大限度保留高频特征和光谱一致性。
    """

    def __init__(self, alpha=0.15, beta=0.1, gamma=0.05, eps=1e-6):
        super().__init__()
        self.alpha = alpha  # 空间梯度权重
        self.beta = beta  # 光谱梯度权重
        self.gamma = gamma  # 拉普拉斯高频权重
        self.eps = eps

        # 定义拉普拉斯卷积核用于高频特征提取
        laplacian_kernel = torch.tensor([[[[-1., -1., -1.],
                                           [-1., 8., -1.],
                                           [-1., -1., -1.]]]])
        self.register_buffer('laplacian_kernel', laplacian_kernel)

    def charbonnier(self, x, y):
        diff = x - y
        return torch.mean(torch.sqrt(diff * diff + self.eps))

    def forward(self, pred, target):
        if pred.dim() == 3:
            pred = pred.unsqueeze(1)
            target = target.unsqueeze(1)

        # 1. 基础重建损失
        loss_base = self.charbonnier(pred, target)

        # 2. 空间梯度损失 (X, Y)
        diff_y_pred = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        diff_x_pred = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        diff_y_target = target[:, :, 1:, :] - target[:, :, :-1, :]
        diff_x_target = target[:, :, :, 1:] - target[:, :, :, :-1]

        loss_grad_spatial = self.charbonnier(diff_y_pred, diff_y_target) + self.charbonnier(diff_x_pred, diff_x_target)

        # 3. 光谱梯度损失 (Z) - 保持光谱维度的物理一致性
        # 注意：这里假设通道维度(dim=1)是光谱维度
        if pred.shape[1] > 1:
            diff_z_pred = pred[:, 1:, :, :] - pred[:, :-1, :, :]
            diff_z_target = target[:, 1:, :, :] - target[:, :-1, :, :]
            loss_grad_spectral = self.charbonnier(diff_z_pred, diff_z_target)
        else:
            loss_grad_spectral = 0.0

        # 4. Laplacian 高频边缘约束 (频域增强)
        # 对每个通道独立进行拉普拉斯滤波
        pred_lap = F.conv2d(pred.reshape(-1, 1, pred.shape[2], pred.shape[3]),
                            self.laplacian_kernel, padding=1).view_as(pred)
        target_lap = F.conv2d(target.reshape(-1, 1, target.shape[2], target.shape[3]),
                              self.laplacian_kernel, padding=1).view_as(target)
        loss_laplacian = self.charbonnier(pred_lap, target_lap)

        return loss_base + self.alpha * loss_grad_spatial + self.beta * loss_grad_spectral + self.gamma * loss_laplacian


