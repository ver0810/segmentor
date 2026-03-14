import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from collections import defaultdict

from einops import rearrange
from timm.models.layers import trunc_normal_

import segm.utils.torch as ptu


def init_weights(m):
    if isinstance(m, nn.Linear):
        trunc_normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)


def resize_pos_embed(posemb, grid_old_shape, grid_new_shape, num_extra_tokens):
    # Rescale the grid of position embeddings when loading from state_dict. Adapted from
    # https://github.com/google-research/vision_transformer/blob/00883dd691c63a6830751563748663526e811cee/vit_jax/checkpoint.py#L224
    posemb_tok, posemb_grid = (
        posemb[:, :num_extra_tokens],
        posemb[0, num_extra_tokens:],
    )
    if grid_old_shape is None:
        gs_old_h = int(math.sqrt(len(posemb_grid)))
        gs_old_w = gs_old_h
    else:
        gs_old_h, gs_old_w = grid_old_shape

    gs_h, gs_w = grid_new_shape
    posemb_grid = posemb_grid.reshape(1, gs_old_h, gs_old_w, -1).permute(0, 3, 1, 2)
    posemb_grid = F.interpolate(posemb_grid, size=(gs_h, gs_w), mode="bilinear")
    posemb_grid = posemb_grid.permute(0, 2, 3, 1).reshape(1, gs_h * gs_w, -1)
    posemb = torch.cat([posemb_tok, posemb_grid], dim=1)
    return posemb


def checkpoint_filter_fn(state_dict, model):
    """ convert patch embedding weight from manual patchify + linear proj to conv"""
    out_dict = {}
    if "model" in state_dict:
        # For deit models
        state_dict = state_dict["model"]
    num_extra_tokens = 1 + ("dist_token" in state_dict.keys())
    patch_size = model.patch_size
    image_size = model.patch_embed.image_size
    for k, v in state_dict.items():
        if k == "pos_embed" and v.shape != model.pos_embed.shape:
            # To resize pos embedding when using model at different size from pretrained weights
            v = resize_pos_embed(
                v,
                None,
                (image_size[0] // patch_size, image_size[1] // patch_size),
                num_extra_tokens,
            )
        out_dict[k] = v
    return out_dict


def padding(im, patch_size, fill_value=0):
    # make the image sizes divisible by patch_size
    H, W = im.size(2), im.size(3)
    pad_h, pad_w = 0, 0
    if H % patch_size > 0:
        pad_h = patch_size - (H % patch_size)
    if W % patch_size > 0:
        pad_w = patch_size - (W % patch_size)
    im_padded = im
    if pad_h > 0 or pad_w > 0:
        im_padded = F.pad(im, (0, pad_w, 0, pad_h), value=fill_value)
    return im_padded


def unpadding(y, target_size):
    H, W = target_size
    H_pad, W_pad = y.size(2), y.size(3)
    # crop predictions on extra pixels coming from padding
    extra_h = H_pad - H
    extra_w = W_pad - W
    if extra_h > 0:
        y = y[:, :, :-extra_h]
    if extra_w > 0:
        y = y[:, :, :, :-extra_w]
    return y


def resize(im, smaller_size):
    h, w = im.shape[2:]
    if h < w:
        ratio = w / h
        h_res, w_res = smaller_size, ratio * smaller_size
    else:
        ratio = h / w
        h_res, w_res = ratio * smaller_size, smaller_size
    if min(h, w) < smaller_size:
        im_res = F.interpolate(im, (int(h_res), int(w_res)), mode="bilinear")
    else:
        im_res = im
    return im_res


def sliding_window(im, flip, window_size, window_stride):
    B, C, H, W = im.shape
    ws = window_size

    windows = {"crop": [], "anchors": []}
    h_anchors = torch.arange(0, H, window_stride)
    w_anchors = torch.arange(0, W, window_stride)
    h_anchors = [h.item() for h in h_anchors if h < H - ws] + [H - ws]
    w_anchors = [w.item() for w in w_anchors if w < W - ws] + [W - ws]
    for ha in h_anchors:
        for wa in w_anchors:
            window = im[:, :, ha : ha + ws, wa : wa + ws]
            windows["crop"].append(window)
            windows["anchors"].append((ha, wa))
    windows["flip"] = flip
    windows["shape"] = (H, W)
    return windows


def merge_windows(windows, window_size, ori_shape):
    ws = window_size
    im_windows = windows["seg_maps"]
    anchors = windows["anchors"]
    C = im_windows[0].shape[0]
    H, W = windows["shape"]
    flip = windows["flip"]

    logit = torch.zeros((C, H, W), device=im_windows.device)
    count = torch.zeros((1, H, W), device=im_windows.device)
    for window, (ha, wa) in zip(im_windows, anchors):
        logit[:, ha : ha + ws, wa : wa + ws] += window
        count[:, ha : ha + ws, wa : wa + ws] += 1
    logit = logit / count
    logit = F.interpolate(
        logit.unsqueeze(0),
        ori_shape,
        mode="bilinear",
    )[0]
    if flip:
        logit = torch.flip(logit, (2,))
    result = F.softmax(logit, 0)
    return result


def inference(
    model,
    ims,
    ims_metas,
    ori_shape,
    window_size,
    window_stride,
    batch_size,
):
    C = model.n_cls
    seg_map = torch.zeros((C, ori_shape[0], ori_shape[1]), device=ptu.device)
    for im, im_metas in zip(ims, ims_metas):
        im = im.to(ptu.device)
        im = resize(im, window_size)
        flip = im_metas["flip"]
        windows = sliding_window(im, flip, window_size, window_stride)
        crops = torch.stack(windows.pop("crop"))[:, 0]
        B = len(crops)
        WB = batch_size
        seg_maps = torch.zeros((B, C, window_size, window_size), device=im.device)
        with torch.no_grad():
            for i in range(0, B, WB):
                f,seg_maps[i : i + WB] = model.forward(crops[i : i + WB])
        windows["seg_maps"] = seg_maps
        im_seg_map = merge_windows(windows, window_size, ori_shape)
        seg_map += im_seg_map
    seg_map /= len(ims)
    return seg_map


def inference_and_decision(
    model,
    model_dec,
    ims,
    ims_metas,
    ori_shape,
    window_size,
    window_stride,
    batch_size,
):
    C = model.n_cls
    seg_map = torch.zeros((C, ori_shape[0], ori_shape[1]), device=ptu.device)
    # 使用一个标量计数器来累计正类预测的数量
    total_pos_preds = 0
    model.eval()
    model_dec.eval()
    for im, im_metas in zip(ims, ims_metas):
        im = im.to(ptu.device)
        im = resize(im, window_size)
        flip = im_metas["flip"]
        windows = sliding_window(im, flip, window_size, window_stride)
        crops = torch.stack(windows.pop("crop"))[:, 0]
        B = len(crops)
        WB = batch_size
        seg_maps = torch.zeros((B, C, window_size, window_size), device=im.device)
        with torch.no_grad():
            for i in range(0, B, WB):
                f, seg_maps[i: i + WB] = model.forward(crops[i: i + WB])
                dec_result = model_dec.forward(f)
                _, dec_result = torch.max(dec_result, 1)
                # 累加这一批次中预测为 1 的数量
                total_pos_preds += dec_result.sum().item()
        windows["seg_maps"] = seg_maps
        im_seg_map = merge_windows(windows, window_size, ori_shape)
        seg_map += im_seg_map
    seg_map /= len(ims)

    # 如果有任何窗口预测为正类，则整张图判定为正类 (1)，否则为负类 (0)
    dec_return = 1 if total_pos_preds > 0 else 0

    return seg_map, dec_return


def inference_and_decision_new(  ## 每张图检验两次
        model,
        model_dec,
        ims,
        ims_metas,
        ori_shape,
        window_size,
        window_stride,
        batch_size,
):
    C = model.n_cls
    seg_map = torch.zeros((C, ori_shape[0], ori_shape[1]), device=ptu.device)
    total_pos_preds = 0
    model.eval()
    model_dec.eval()

    for im, im_metas in zip(ims, ims_metas):
        im = im.to(ptu.device)
        im = resize(im, window_size)
        flip = im_metas["flip"]

        # 生成原始窗口和平移窗口
        windows = []
        for offset in [0, window_size // 2]:  # 两次生成，偏移0和半窗口
            w = sliding_window_new(
                im,
                flip,
                window_size,
                window_stride,
                offset_h=offset,
                offset_w=offset
            )
            windows.append(w)

        # 合并两次窗口结果
        combined_windows = {
            "crop": windows[0]["crop"] + windows[1]["crop"],
            "anchors": windows[0]["anchors"] + windows[1]["anchors"],
            "flip": flip,
            "shape": windows[0]["shape"]
        }

        crops = torch.stack(combined_windows.pop("crop"))[:, 0]
        B = len(crops)
        WB = batch_size

        seg_maps = torch.zeros((B, C, window_size, window_size), device=im.device)
        with torch.no_grad():
            for i in range(0, B, WB):
                # 前向传播
                f, seg_maps[i: i + WB] = model.forward(crops[i: i + WB])
                dec_result = model_dec.forward(f)
                _, dec_result = torch.max(dec_result, 1)
                total_pos_preds += dec_result.sum().item()

        # 合并分割结果（仅使用原始窗口）
        windows[0]["seg_maps"] = seg_maps[:len(windows[0]["crop"])]
        windows[1]["seg_maps"] = seg_maps[len(windows[0]["crop"]):]

        # 合并两种窗口的分割结果
        im_seg_map = merge_windows(windows[0], window_size, ori_shape)
        im_seg_map += merge_windows(windows[1], window_size, ori_shape)
        seg_map += im_seg_map / 2  # 平均两种窗口的结果

    seg_map /= len(ims)

    dec_return = 1 if total_pos_preds > 0 else 0

    return seg_map, dec_return


def sliding_window_new(im, flip, window_size, window_stride, offset_h=0, offset_w=0):
    B, C, H, W = im.shape
    ws = window_size

    def get_anchors(offset, max_size, stride):
        anchors = []
        current = offset
        # 确保初始位置有效
        current = max(min(current, max_size - ws), 0)

        # 生成完整窗口锚点
        while current + ws <= max_size:
            anchors.append(current)
            if current + stride + ws > max_size:
                break
            current += stride

        # 确保至少一个锚点（如果可能）
        if not anchors and max_size >= ws:
            anchors.append(max(0, max_size - ws))

        # 补充最后一个可能被截断的窗口
        if anchors and (anchors[-1] + ws) < max_size:
            anchors.append(max_size - ws)

        return anchors

    h_anchors = get_anchors(offset_h, H, window_stride)
    w_anchors = get_anchors(offset_w, W, window_stride)

    windows = {"crop": [], "anchors": []}
    for ha in h_anchors:
        for wa in w_anchors:
            window = im[:, :, ha:ha + ws, wa:wa + ws]
            windows["crop"].append(window)
            windows["anchors"].append((ha, wa))

    windows["flip"] = flip
    windows["shape"] = (H, W)
    return windows


from pytorch_grad_cam import GradCAM, HiResCAM, ScoreCAM, GradCAMPlusPlus, AblationCAM, XGradCAM, EigenCAM, FullGrad
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


def generate_cam(
        seg_model,
        dec_model,
        ims,
        ims_metas,
        ori_shape,
        window_size,
        window_stride,
        batch_size,
        target_layers
):
    batch_size = 1
    class CombinedModel(nn.Module):
        def __init__(self, seg, dec):
            super().__init__()
            self.seg = seg
            self.dec = dec

        def forward(self, x):
            features, _ = self.seg(x)  # 只获取特征，忽略分割输出
            dec_result = self.dec(features)
            # _, dec_result = torch.max(dec_result, 1)
            return dec_result

    # 初始化组合模型和CAM
    comb_model = CombinedModel(seg_model, dec_model)
    cam = GradCAM(
        model=comb_model,
        target_layers=target_layers,
        # use_cuda=torch.cuda.is_available()
    )

    cam_map = torch.zeros(ori_shape, device=ptu.device)
    comb_model.eval()

    for im, im_metas in zip(ims, ims_metas):
        im = im.to(ptu.device)
        im = resize(im, window_size)
        flip = im_metas["flip"]
        windows = sliding_window(im, flip, window_size, window_stride)
        crops = torch.stack(windows.pop("crop"))[:, 0]

        # 存储每个crop的CAM
        cam_maps = torch.zeros((len(crops), window_size, window_size), device=im.device)

        # with torch.no_grad():
        #     # 先获取所有预测类别
        #     all_preds = []
        #     for i in range(0, len(crops), batch_size):
        #         output = comb_model(crops[i:i + batch_size])
        #         _, preds = torch.max(output, 1)
        #         all_preds.append(preds)
        #     all_preds = torch.cat(all_preds)

        # 生成CAM
        with torch.set_grad_enabled(True):  # 需要梯度计算
            for i in range(0, len(crops), batch_size):
                batch = crops[i:i + batch_size].requires_grad_(True)
                targets = [ClassifierOutputTarget(1) ]
                # targets = [ClassifierOutputTarget(int(p)) for p in all_preds[i:i + batch_size]]

                grayscale_cam = cam(
                    input_tensor=batch,
                    targets=targets,
                    aug_smooth=False
                )
                cam_maps[i:i + batch_size] = torch.from_numpy(grayscale_cam).to(im.device)

        # 合并窗口到原始尺寸
        windows["cam_maps"] = cam_maps
        im_cam_map = merge_windows_cam(windows, window_size, ori_shape, key="cam_maps")
        cam_map += im_cam_map

    return cam_map / len(ims)  # 平均多尺度结果


def merge_windows_cam(windows, window_size, ori_shape, key="cam_maps"):
    """专门用于合并CAM的窗口合并函数"""
    h, w = ori_shape
    merge_map = torch.zeros((h, w), device=windows[key].device)
    count_map = torch.zeros((h, w), device=windows[key].device)

    # 修复点：将 (x, y) 改为 (y, x) 以正确解包锚点
    for idx, (y, x) in enumerate(windows["anchors"]):  # 修改此行
        cam = windows[key][idx]
        x_end = min(x + window_size, w)
        y_end = min(y + window_size, h)

        # 裁剪CAM到实际有效区域
        valid_cam = cam[:y_end - y, :x_end - x]

        merge_map[y:y_end, x:x_end] += valid_cam
        count_map[y:y_end, x:x_end] += 1

    return merge_map / torch.clamp(count_map, min=1)



def num_params(model):
    model_parameters = filter(lambda p: p.requires_grad, model.parameters())
    n_params = sum([torch.prod(torch.tensor(p.size())) for p in model_parameters])
    return n_params.item()


