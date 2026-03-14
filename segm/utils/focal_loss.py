import torch
import torch.nn.functional as F
import numpy as np


class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=None, gamma=2, ignore_index=255, reduction='mean'):
        """
        Focal Loss 计算公式用于处理类别不平衡问题。

        参数：
        - alpha: 每个类别的权重值，长度为类别数C的张量。若为None，则默认为 0.25。
        - gamma: 调整难易样本对损失的影响，通常使用2。
        - ignore_index: 无效类别的标签，默认为255，表示需要忽略的类别。
        - reduction: 损失的归约方式（'none' | 'mean' | 'sum'），默认为 'mean'。
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.reduction = reduction

    def forward(self, logits, target):
        """
        计算 Focal Loss。

        参数：
        - logits: 预测输出，形状 (B, C, H, W)。
        - target: 真实标签，形状 (B, H, W)，每个像素的标签为类别数 (0, 1, ..., C-1)。

        返回：
        - 损失值：根据指定的归约方式返回损失。
        """

        # 将 target 中的 255 位置忽略掉
        mask = target != self.ignore_index  # (B, H, W)，忽略掉目标为 ignore_index 的像素
        target = target * mask  # 将 ignore_index 的位置置为 0

        # 转换为 one-hot 格式 (B, C, H, W)，这样可以方便计算每个像素的类别概率
        target_one_hot = torch.zeros_like(logits).scatter_(1, target.unsqueeze(1), 1)

        # 计算 softmax 概率分布
        probs = F.softmax(logits, dim=1)  # (B, C, H, W)

        # 选取每个像素的预测概率
        p_t = probs.gather(1, target.unsqueeze(1))  # (B, 1, H, W)

        # 如果 alpha 是 None，默认设置为每个类别 0.25
        if self.alpha is None:
            self.alpha = torch.full_like(logits.size(), 0.25).to(logits.device)

        # 如果 alpha 是一个张量，则将其与每个类别的损失值结合
        alpha = self.alpha[target]  # (B, H, W)，每个像素的类别权重

        # 计算 Focal Loss
        focal_loss = -alpha * (1 - p_t) ** self.gamma * torch.log(p_t + 1e-8)

        # 如果有忽略的类别，则忽略计算该类别的损失
        focal_loss = focal_loss * mask.unsqueeze(1)  # (B, C, H, W)，使用 mask 来屏蔽 ignore_index 类别的损失

        # 损失的汇总方式
        if self.reduction == 'mean':
            return focal_loss.sum() / mask.sum()  # 这里除以 mask.sum() 来处理忽略的类别
        elif self.reduction == 'sum':
            return focal_loss.sum()
        elif self.reduction == 'none':
            return focal_loss


# 使用示例
if __name__ == "__main__":
    B, C, H, W = 2, 6, 4, 4  # 假设批量大小2，类别数6，图像大小4x4
    logits = torch.randn(B, C, H, W, requires_grad=True)  # 随机生成预测的logits
    target = torch.randint(0, C, (B, H, W))  # 随机生成真实标签，范围 [0, C-1]
    target[0, 0, 0] = 255  # 将一个位置的目标标签设置为 ignore_index（255）

    # 定义 Focal Loss，alpha 为每个类别不同的权重
    alpha = torch.tensor([0.1, 0.25, 0.4, 0.2, 0.1, 0.15]).float()  # 对每个类别设置不同的权重
    focal_loss = FocalLoss(alpha=alpha, gamma=2, reduction='mean', ignore_index=255)

    # 计算损失
    loss = focal_loss(logits, target)
    print("Focal Loss:", loss.item())
