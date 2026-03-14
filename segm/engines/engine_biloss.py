import pandas as pd
import torch
import torch.nn as nn
import math

from sympy import false

from segm.utils.logger import MetricLogger
from segm.core.metrics import gather_data, compute_metrics
from segm.model import utils
from segm.data.utils import IGNORE_LABEL
import segm.utils.torch as ptu
from segm.utils.focal_loss import FocalLoss
import numpy as np

import torch.nn.functional as F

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

class FocalLoss_singlealpha(torch.nn.Module):
    def __init__(self, alpha=0.25, gamma=2, ignore_index=255, reduction='mean'):
        """
        Focal Loss 计算公式用于处理类别不平衡问题。

        参数：
        - alpha: 类别平衡因子。调整每个类别的影响。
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

        # 计算 Focal Loss
        focal_loss = -self.alpha * (1 - p_t) ** self.gamma * torch.log(p_t + 1e-8)

        # 如果有忽略的类别，则忽略计算该类别的损失
        focal_loss = focal_loss * mask.unsqueeze(1)  # (B, C, H, W)，使用 mask 来屏蔽 ignore_index 类别的损失

        # 损失的汇总方式
        if self.reduction == 'mean':
            return focal_loss.sum() / mask.sum()  # 这里除以 mask.sum() 来处理忽略的类别
        elif self.reduction == 'sum':
            return focal_loss.sum()
        elif self.reduction == 'none':
            return focal_loss




# 两个loss同时训练
def train_one_epoch(
    model,
    model_decision,
    data_loader,
    optimizer,
    optimizer_dec,
    lr_scheduler,
    lr_scheduler_dec,
    epoch,
    amp_autocast,
    loss_scaler,
    writer,
    seg_loss_weight,
    dec_loss_weight,
):
    global focal_loss,criterion
    ## 是否使用focal loss
    use_focal_loss = True
    if use_focal_loss:
        alpha = torch.tensor([0.0, 0.25, 0.5, 0.1, 0.15, 0.03]).float().cuda()  # 对每个类别设置不同的权重
        focal_loss = FocalLoss(alpha=alpha, gamma=2, reduction='mean', ignore_index=255)
    else:
        criterion = torch.nn.CrossEntropyLoss(ignore_index=IGNORE_LABEL)

    logger = MetricLogger(delimiter="  ")
    header = f"Epoch: [{epoch}]"
    print_freq = 100


    model.train()
    model.to(ptu.device)

    data_loader.set_epoch(epoch)
    num_updates = epoch * len(data_loader)

    total_correct = 0
    total_samples = 0
    running_loss = 0
    for batch in logger.log_every(data_loader, print_freq, header):
        optimizer.zero_grad()
        optimizer_dec.zero_grad()
        im = batch["im"].to(ptu.device)  # im(8,3,512,512) ade same
        seg_gt = batch["segmentation"].long().to(ptu.device) # seg_gt(8,512,512) same

        with amp_autocast():
            f,seg_pred = model.forward(im) # seg_pred(8,6,512,512) 5->150
            # f_clone = f.clone().detach()

            if use_focal_loss:
                loss = focal_loss(seg_pred, seg_gt)
            else:
                loss = criterion(seg_pred, seg_gt)

        loss_value = loss.item()
        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value), force=True)


        # ----------------------decision net----------------------------------------
        criterion_dec = nn.CrossEntropyLoss()
        model_decision.train()


        # def get_dec_gt(tensor):
        #     # 检查每个元素是否在 1 到 4 的范围内
        #     condition = (tensor >= 0) & (tensor <= 3)
        #     # 检查每个样本在维度 (1, 2) 上是否至少有一个元素满足条件
        #     has_1_to_4 = torch.any(condition, dim=(1, 2))
        #     # 将布尔值转换为整数（True -> 1, False -> 0）
        #     result = has_1_to_4.to(torch.float)
        #     result = result.unsqueeze(1)
        #     return result

        def get_dec_gt(tensor):
            # 检查每个元素是否在 0 到 3 的范围内
            condition = (tensor >= 0) & (tensor <= 3)
            # 检查每个样本在维度 (1, 2) 上是否至少有一个元素满足条件
            has_0_to_3 = torch.any(condition, dim=(1, 2))
            # 将布尔值转换为整数（True -> 1, False -> 0），并转换为 torch.long 类型
            result = has_0_to_3.to(torch.long)
            return result

        # f_clone = f_clone.argmax(1).float().unsqueeze(1)
        # im_clone = im.clone().detach().cuda()
        # f_clone.cuda()
        # print(f_clone.shape)
        model_decision.cuda()
        f = f.cuda()
        dec_pred = model_decision.forward(f)
        dec_gt = get_dec_gt(seg_gt).cuda()
        # print(seg_gt[:5, :5, :5])
        # print(dec_pred)
        # print(dec_gt)
        loss_dec = criterion_dec(dec_pred, dec_gt)

        loss_value_dec = loss_dec.item()
        if not math.isfinite(loss_value_dec):
            print("Loss is {}, stopping training".format(loss_value_dec), force=True)




        total_loss = dec_loss_weight * loss_dec+ seg_loss_weight * loss


        torch.cuda.synchronize()

        logger.update(
            loss=loss.item(),
            loss_dec=loss_dec.item(),
            learning_rate=optimizer.param_groups[0]["lr"],
            learning_rate_dec=optimizer_dec.param_groups[0]["lr"],
        )
        total_loss.backward()
        optimizer_dec.step()
        optimizer.step()

        num_updates += 1
        lr_scheduler.step_update(num_updates=num_updates)
        lr_scheduler_dec.step_update(num_updates=num_updates)



        running_loss += loss_dec.item()

        _, dec_pred = torch.max(dec_pred, 1)
        total_correct += (dec_pred == dec_gt).sum().item()
        total_samples += dec_gt.size(0)

        # predicted = (dec_pred > 0.5).int().view(-1,1)
        # total_correct += (predicted == dec_gt).sum().item()
        # total_samples += dec_gt.size(0)


        # print(f'Epoch {epoch + 1}, Loss: {loss_value_dec:.4f}, Accuracy: {accuracy * 100:.2f}%')
        # -------------------------------------------------------------------------


    accuracy = total_correct / total_samples
    print(f"epoch {epoch} Acc:{accuracy} Loss_dec:{running_loss}")
    # 记录到 TensorBoard
    writer.add_scalar('Accuracy_decision/train', accuracy, epoch)
    writer.add_scalar('Loss_decision/train', running_loss, epoch)
    writer.add_scalar('lr_decision/train', optimizer_dec.param_groups[0]['lr'], epoch)
    writer.add_scalar('Loss/train', loss.item(), epoch)
    writer.add_scalar('lr/train', optimizer.param_groups[0]["lr"], epoch)



    return logger


@torch.no_grad()
def evaluate(
    model,
    # decision_net,
    data_loader,
    val_seg_gt,
    window_size,
    window_stride,
    amp_autocast,
):
    model_without_ddp = model
    if hasattr(model, "module"):
        model_without_ddp = model.module
    logger = MetricLogger(delimiter="  ")
    header = "Eval:"
    print_freq = 50

    val_seg_pred = {}
    model.eval()
    for batch in logger.log_every(data_loader, print_freq, header):
        ims = [im.to(ptu.device) for im in batch["im"]]
        ims_metas = batch["im_metas"]
        ori_shape = ims_metas[0]["ori_shape"]
        ori_shape = (ori_shape[0].item(), ori_shape[1].item())
        filename = batch["im_metas"][0]["ori_filename"][0]

        with amp_autocast():
            seg_pred = utils.inference(
                model_without_ddp,
                ims,
                ims_metas,
                ori_shape,
                window_size,
                window_stride,
                batch_size=1,
            )
            seg_pred = seg_pred.argmax(0)

        seg_pred = seg_pred.cpu().numpy()
        val_seg_pred[filename] = seg_pred

    val_seg_pred = gather_data(val_seg_pred)
    scores = compute_metrics(
        val_seg_pred,
        val_seg_gt,
        data_loader.unwrapped.n_cls,
        ignore_index=IGNORE_LABEL,
        distributed=ptu.distributed,
    )

    for k, v in scores.items():
        logger.update(**{f"{k}": v, "n": 1})

    return logger


def get_dec_gt(tensor):
    # Check if any pixels belong to the specified classes (0-3 after reduce_zero_label)
    # Original classes 1, 2, 3, 4 (Crack, ACrack, Wetspot, Efflorescence)
    condition = (tensor >= 0) & (tensor <= 3)
    # 检查是否至少有一个像素满足条件
    has_target_classes = torch.any(condition)
    # 将布尔值转换为整数（True -> 1, False -> 0）
    result = int(has_target_classes)
    return result

@torch.no_grad()
def evaluate_dec(
    model,
    decision_net,
    data_loader,
    val_seg_gt,
    window_size,
    window_stride,
    amp_autocast,
    writer,
    epoch,
):
    model_without_ddp = model.cuda()
    decision_net.cuda()
    if hasattr(model, "module"):
        model_without_ddp = model.module
    logger = MetricLogger(delimiter="  ")
    header = "Eval:"
    print_freq = 50

    model.eval()
    decision_net.eval()

    total_correct = 0
    total_samples = 0

    false_positive = 0
    false_negative = 0

    for batch in logger.log_every(data_loader, print_freq, header):
        ims = [im.to(ptu.device) for im in batch["im"]]
        ims_metas = batch["im_metas"]
        ori_shape = ims_metas[0]["ori_shape"]
        ori_shape = (ori_shape[0].item(), ori_shape[1].item())
        filename = batch["im_metas"][0]["ori_filename"][0]

        with amp_autocast():
            seg_map, dec_pred = utils.inference_and_decision(
                model_without_ddp,
                decision_net,
                ims,
                ims_metas,
                ori_shape,
                window_size,
                window_stride,
                batch_size=1,
            )

        # val_seg_gt[filename] is expected to be a numpy array or tensor
        gt_tensor = torch.tensor(val_seg_gt[filename]) if not torch.is_tensor(val_seg_gt[filename]) else val_seg_gt[filename]
        dec_gt = get_dec_gt(gt_tensor)
        
        if dec_pred == dec_gt:
            total_correct += 1
        
        # 假阳性 (FP): 预测为正类 (1)，但实际为负类 (0)
        if dec_pred == 1 and dec_gt == 0:
            false_positive += 1
        # 假阴性 (FN): 预测为负类 (0)，但实际为正类 (1)
        if dec_pred == 0 and dec_gt == 1:
            false_negative += 1
            
        total_samples += 1

    accuracy = total_correct / total_samples
    print(f"val_Acc: {accuracy:.4f} FP: {false_positive} FN: {false_negative}")
    
    logger.update(
        val_acc = accuracy,
        fn = false_negative,
        fp = false_positive
    )
    writer.add_scalar('val_acc/val', accuracy, epoch)
    writer.add_scalar('fn/val', false_negative, epoch)
    writer.add_scalar('fp/val', false_positive, epoch)

    return logger
