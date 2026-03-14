import sys
from pathlib import Path
import yaml
import json
import numpy as np
import torch
import click
import argparse

from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
from torchvision import models

from segm.utils import distributed
import segm.utils.torch as ptu
from segm import config

from segm.model.decision_network import DecisionNet,SimpleClassifier1,EnhancedClassifier,ConvEnhancedClassifier,SimpleClassifier_only_avgpool
from segm.model.factory import create_segmenter
from segm.optim.factory import create_optimizer, create_scheduler
from segm.data.factory import create_dataset
from segm.model.utils import num_params
from segm.model.factory import load_model

from timm.utils import NativeScaler
from contextlib import suppress

from segm.utils.distributed import sync_model
from segm.engine import train_one_epoch, evaluate_dec

torch.autograd.set_detect_anomaly(True)



@click.command(help="")
@click.option("--log-dir", type=str, default='/home/pc/CODE/segmenter-master/seg_dec_data/vit_base_patch16_384_focal_cutmix_seg0.5',help="logging directory")
@click.option("--dataset", default='kaggle',type=str)
@click.option("--im-size", default=None, type=int, help="dataset resize size")
@click.option("--crop-size", default=None, type=int)
@click.option("--window-size", default=None, type=int)
@click.option("--window-stride", default=None, type=int)
@click.option("--backbone", default="vit_tiny_patch16_384", type=str)
@click.option("--decoder", default="mask_transformer", type=str)
@click.option("--optimizer", default="sgd", type=str)
@click.option("--scheduler", default="polynomial", type=str)
@click.option("--weight-decay", default=0.0, type=float)
@click.option("--dropout", default=0.0, type=float)
@click.option("--drop-path", default=0.1, type=float)
@click.option("--batch-size", default=None, type=int)
@click.option("--epochs", default=None, type=int)
@click.option("-lr", "--learning-rate", default=None, type=float)
@click.option("--normalization", default='kaggle', type=str)
@click.option("--eval-freq", default=None, type=int)
@click.option("--amp/--no-amp", default=False, is_flag=True)
@click.option("--resume/--no-resume", default=True, is_flag=True)
# @click.option("--tensorboarddir", default="vit_base_patch16_384_EnhancedClassifier/tensorboard")
def main(
    log_dir,
    dataset,
    im_size,
    crop_size,
    window_size,
    window_stride,
    backbone,
    decoder,
    optimizer,
    scheduler,
    weight_decay,
    dropout,
    drop_path,
    batch_size,
    epochs,
    learning_rate,
    normalization,
    eval_freq,
    amp,
    resume,

):
    # start distributed mode
    ptu.set_gpu_mode(True)
    distributed.init_process()

    tensorboarddir = log_dir + "/tensorboard"
    seg_loss_weight = 0.8
    dec_loss_weight = 0.2

    # set up configuration
    cfg = config.load_config()  # 读取所有数据集的config
    model_cfg = cfg["model"][backbone]
    dataset_cfg = cfg["dataset"][dataset] # 选择当前数据集的config
    if "mask_transformer" in decoder:
        decoder_cfg = cfg["decoder"]["mask_transformer"]
    else:
        decoder_cfg = cfg["decoder"][decoder]

    # model config
    if not im_size:
        im_size = dataset_cfg["im_size"]
    if not crop_size:
        crop_size = dataset_cfg.get("crop_size", im_size)
    if not window_size:
        window_size = dataset_cfg.get("window_size", im_size)
    if not window_stride:
        window_stride = dataset_cfg.get("window_stride", im_size)

    model_cfg["image_size"] = (crop_size, crop_size)
    model_cfg["backbone"] = backbone
    model_cfg["dropout"] = dropout
    model_cfg["drop_path_rate"] = drop_path
    decoder_cfg["name"] = decoder
    model_cfg["decoder"] = decoder_cfg

    # dataset config
    world_batch_size = dataset_cfg["batch_size"]
    num_epochs = dataset_cfg["epochs"]
    lr = dataset_cfg["learning_rate"]
    if batch_size:
        world_batch_size = batch_size
    if epochs:
        num_epochs = epochs
    if learning_rate:
        lr = learning_rate
    if eval_freq is None:
        eval_freq = dataset_cfg.get("eval_freq", 1)

    if normalization:
        model_cfg["normalization"] = normalization



    # experiment config
    batch_size = world_batch_size // ptu.world_size
    variant = dict(
        world_batch_size=world_batch_size,
        version="normal",
        resume=resume,
        dataset_kwargs=dict(
            dataset=dataset,
            image_size=im_size,
            crop_size=crop_size,
            batch_size=batch_size,
            normalization=model_cfg["normalization"],
            split="train",
            num_workers=5,
        ),
        algorithm_kwargs=dict(
            batch_size=batch_size,
            start_epoch=0,
            num_epochs=num_epochs,
            eval_freq=eval_freq,
        ),
        optimizer_kwargs=dict(
            opt=optimizer,
            lr=lr,
            weight_decay=weight_decay,
            momentum=0.9,
            clip_grad=None,
            sched=scheduler,
            epochs=num_epochs,
            min_lr=1e-5,
            poly_power=0.9,
            poly_step_size=1,
        ),
        net_kwargs=model_cfg,
        amp=amp,
        log_dir=log_dir,
        inference_kwargs=dict(
            im_size=im_size,
            window_size=window_size,
            window_stride=window_stride,
        ),
    )

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = log_dir / "checkpoint.pth"
    decision_checkpoint_path = log_dir / "decision_checkpoint.pth"

    # dataset
    dataset_kwargs = variant["dataset_kwargs"]

    train_loader = create_dataset(dataset_kwargs)
    val_kwargs = dataset_kwargs.copy()
    val_kwargs["split"] = "val"
    val_kwargs["batch_size"] = 1
    val_kwargs["crop"] = False
    val_loader = create_dataset(val_kwargs)
    n_cls = train_loader.unwrapped.n_cls

    # model
    net_kwargs = variant["net_kwargs"]
    net_kwargs["n_cls"] = n_cls
    model = create_segmenter(net_kwargs)
    model.to(ptu.device)

    # optimizer
    optimizer_kwargs = variant["optimizer_kwargs"]
    optimizer_kwargs["iter_max"] = len(train_loader) * optimizer_kwargs["epochs"]
    optimizer_kwargs["iter_warmup"] = 0.0
    opt_args = argparse.Namespace()
    opt_vars = vars(opt_args)
    for k, v in optimizer_kwargs.items():
        opt_vars[k] = v
    optimizer = create_optimizer(opt_args, model)
    lr_scheduler = create_scheduler(opt_args, optimizer)

    num_iterations = 0
    amp_autocast = suppress
    loss_scaler = None
    if amp:
        amp_autocast = torch.cuda.amp.autocast
        loss_scaler = NativeScaler()

    # resume
    sync_model(log_dir, model)
    if resume and checkpoint_path.exists():
        print(f"Resuming training from checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        # optimizer.load_state_dict(checkpoint["optimizer"])
        # if loss_scaler and "loss_scaler" in checkpoint:
        #     loss_scaler.load_state_dict(checkpoint["loss_scaler"])
        # lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
        # variant["algorithm_kwargs"]["start_epoch"] = checkpoint["epoch"] + 1
        # variant["algorithm_kwargs"]["start_epoch"] = 0
    # else:
    #     sync_model(log_dir, model)

    if ptu.distributed:
        model = DDP(model, device_ids=[ptu.device], find_unused_parameters=True)

    # save config
    variant_str = yaml.dump(variant)
    print(f"Configuration:\n{variant_str}")
    variant["net_kwargs"] = net_kwargs
    variant["dataset_kwargs"] = dataset_kwargs
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / "variant.yml", "w") as f:
        f.write(variant_str)

    # train
    start_epoch = variant["algorithm_kwargs"]["start_epoch"]
    # num_epochs = variant["algorithm_kwargs"]["num_epochs"]
    num_epochs = 1500
    # eval_freq = variant["algorithm_kwargs"]["eval_freq"]
    eval_freq = 5

    model_without_ddp = model
    if hasattr(model, "module"):
        model_without_ddp = model.module

    val_seg_gt = val_loader.dataset.get_gt_seg_maps()

    print(f"Train dataset length: {len(train_loader.dataset)}")
    print(f"Val dataset length: {len(val_loader.dataset)}")
    print(f"Encoder parameters: {num_params(model_without_ddp.encoder)}")
    print(f"Decoder parameters: {num_params(model_without_ddp.decoder)}")
#-----------------------------------------------------------------------------------------------------------------
    # decision_net = DecisionNet(init_weights=True)
    # decision_net = SimpleClassifier1()
    decision_net = ConvEnhancedClassifier()
    # decision_net = EnhancedClassifier()
    # decision_net = SimpleClassifier_only_avgpool()
    # 加载 ResNet-18 模型，去掉最后一层，修改为二分类输出
    # decision_net = models.resnet18(pretrained=False)
    # decision_net.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False) # 输入改称6通道
    # decision_net.fc = nn.Linear(decision_net.fc.in_features, 2)  # 2 分类输出


    # optimizer_dec = torch.optim.Adam(decision_net.parameters(), lr=0.001)



    # 假设你的分类网络为 classifier_net
    optimizer_dec = torch.optim.SGD(
        decision_net.parameters(),
        lr=0.001,  # 对应 initial_lr 和 lr
        momentum=0.9,
        dampening=0,
        weight_decay=0.0,
        nesterov=True,
        # 以下参数可选，通常保持默认即可：
        # maximize=False,
        # differentiable=False,
        # foreach=None,
        # fused=None
    )
    lr_scheduler_dec = create_scheduler(opt_args, optimizer_dec)

    writer = SummaryWriter(log_dir=tensorboarddir)  # 创建 TensorBoard 实例，记录训练过程

    #
    # model_path = "vit_base_patch16_384_1000epoch/checkpoint.pth"
    # model_dir = Path(model_path).parent
    # model, variant = load_model(model_path)




# ------------------------------------------------------------------------------------------------------------


    for epoch in range(start_epoch, num_epochs):
        # train for one epoch
        train_logger = train_one_epoch(
            model,
            decision_net,
            train_loader,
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
        )

        # save checkpoint
        if ptu.dist_rank == 0:
            snapshot = dict(
                model=model_without_ddp.state_dict(),
                optimizer=optimizer.state_dict(),
                n_cls=model_without_ddp.n_cls,
                lr_scheduler=lr_scheduler.state_dict(),
            )
            if loss_scaler is not None:
                snapshot["loss_scaler"] = loss_scaler.state_dict()
            snapshot["epoch"] = epoch
            torch.save(snapshot, checkpoint_path)
            torch.save(decision_net.state_dict(), decision_checkpoint_path)

        # evaluate
        eval_epoch = epoch % eval_freq == 0 or epoch == num_epochs - 1
        if eval_epoch:
            eval_logger = evaluate_dec(
                model,
                decision_net,
                val_loader,
                val_seg_gt,
                window_size,
                window_stride,
                amp_autocast,
                writer,
                epoch
            )
            print(f"Stats [{epoch}]:", eval_logger, flush=True)
            print("")

        # log stats
        if ptu.dist_rank == 0:
            train_stats = {
                k: meter.global_avg for k, meter in train_logger.meters.items()
            }
            val_stats = {}
            # if eval_epoch:
            #     val_stats = {
            #         k: meter.global_avg for k, meter in eval_logger.meters.items()
            #     }

            log_stats = {
                **{f"train_{k}": v for k, v in train_stats.items()},
                **{f"val_{k}": v for k, v in val_stats.items()},
                "epoch": epoch,
                "num_updates": (epoch + 1) * len(train_loader),
            }

            with open(log_dir / "log.txt", "a") as f:
                f.write(json.dumps(log_stats) + "\n")

    distributed.barrier()
    distributed.destroy_process()
    sys.exit(1)


if __name__ == "__main__":
    main()
