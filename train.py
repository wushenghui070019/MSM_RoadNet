import datetime
import os
from functools import partial
import argparse
import yaml
from types import SimpleNamespace

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.optim as optim
from torch.utils.data import DataLoader

from nets.unet_training import get_lr_scheduler, set_optimizer_lr, weights_init
from utils.callbacks import EvalCallback, LossHistory
from utils.dataloader import UnetDataset, unet_dataset_collate
from utils.utils import (download_weights, seed_everything, show_config,
                         worker_init_fn, count_parameters)
from utils.utils_fit import fit_one_epoch


def parse_args():
    parser = argparse.ArgumentParser(description="Train UNet with config")
    parser.add_argument('--config', type=str, default='config/config.yaml', help='Path to config file')
    args = parser.parse_args()

    # Only load config file, ignore other command line arguments
    if args.config and os.path.exists(args.config):
        with open(args.config, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
        print(f"Loaded config: {args.config}")
    else:
        raise FileNotFoundError(f"Config file {args.config} not found.")

    # Convert dict to namespace
    cfg = SimpleNamespace(**cfg)
    return cfg



if __name__ == "__main__":
    cfg = parse_args()

    # Read config
    Cuda = getattr(cfg, "device", "cuda") != "cpu" and torch.cuda.is_available()
    seed = getattr(cfg, "seed", 11)
    distributed = getattr(cfg, "distributed", False)
    sync_bn = getattr(cfg, "sync_bn", False)
    fp16 = getattr(cfg, "fp16", False)
    in_channels = getattr(cfg, "in_channels", 12)
    num_classes = getattr(cfg, "num_classes", 2)
    backbone = getattr(cfg, "backbone", "resnet50")
    pretrained = getattr(cfg, "pretrained", False)
    model_path = getattr(cfg, "model_path", "")
    input_shape = getattr(cfg, "input_shape", [128, 128])
    Init_Epoch = getattr(cfg, "init_epoch", 0)
    Freeze_Epoch = getattr(cfg, "freeze_epoch", 50)
    UnFreeze_Epoch = getattr(cfg, "unfreeze_epoch", 1000)
    Freeze_batch_size = getattr(cfg, "freeze_batch_size", 2)
    Unfreeze_batch_size = getattr(cfg, "unfreeze_batch_size", 2)
    Freeze_Train = getattr(cfg, "freeze_train", False)
    optimizer_type = getattr(cfg, "optimizer_type", "adam")
    momentum = getattr(cfg, "momentum", 0.9)
    weight_decay = getattr(cfg, "weight_decay", 0)
    lr_decay_type = getattr(cfg, "lr_decay_type", "cos")
    Init_lr = getattr(cfg, "init_lr", 0.0001)
    Min_lr = getattr(cfg, "min_lr", Init_lr * 0.01)
    save_period = getattr(cfg, "save_period", 10)
    save_dir = getattr(cfg, "save_dir", "logs")
    eval_flag = getattr(cfg, "eval_flag", True)
    eval_period = getattr(cfg, "eval_period", 5)
    VOCdevkit_path = getattr(cfg, "VOCdevkit_path", "datasets/final")
    dice_loss = getattr(cfg, "dice_loss", True)
    focal_loss = getattr(cfg, "focal_loss", False)
    edge_loss = getattr(cfg, "edge_loss", False)
    num_workers = getattr(cfg, "num_workers", 4)

    cfg.init_lr = float(cfg.init_lr)
    cfg.min_lr = float(cfg.min_lr)

    # Save used config
    os.makedirs(save_dir, exist_ok=True)
    time_str = datetime.datetime.strftime(datetime.datetime.now(), '%Y_%m_%d_%H_%M_%S')
    log_dir = os.path.join(save_dir, f"loss_{time_str}")
    os.makedirs(log_dir, exist_ok=True)
    config_save_path = os.path.join(log_dir, "config.yaml")
    with open(config_save_path, 'w') as f:
        yaml.dump(vars(cfg), f, default_flow_style=False)
    print(f"Saved config to {config_save_path}")



    # Set random seed
    seed_everything(seed)

    # Setup device
    ngpus_per_node = torch.cuda.device_count()
    local_rank = 0
    rank = 0
    if distributed:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ["RANK"])
        device = torch.device("cuda", local_rank)
        if local_rank == 0:
            print(f"[{os.getpid()}] (rank = {rank}, local_rank = {local_rank}) training...")
            print("Gpu Device Count : ", ngpus_per_node)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Download weights
    if pretrained:
        if distributed:
            if local_rank == 0:
                download_weights(backbone)
            dist.barrier()
        else:
            download_weights(backbone)

    # Build model
    # Dynamically select model type
    model_type = getattr(cfg, "model_type", "Unet")  # Default to Unet

    # Build model
    if model_type == "MSM_RoadNet":
        from nets.MSM_RoadNet import MSM_RoadNet
        model = MSM_RoadNet(num_classes=num_classes, in_channels=in_channels)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    total_params, trainable_params = count_parameters(model)

    if not pretrained and model_path == '':
        weights_init(model)
    if model_path != '':
        if local_rank == 0:
            print('Load weights {}.'.format(model_path))
        model_dict = model.state_dict()
        pretrained_dict = torch.load(model_path, map_location=device)
        load_key, no_load_key, temp_dict = [], [], {}
        for k, v in pretrained_dict.items():
            if k in model_dict.keys() and np.shape(model_dict[k]) == np.shape(v):
                temp_dict[k] = v
                load_key.append(k)
            else:
                no_load_key.append(k)
        model_dict.update(temp_dict)
        model.load_state_dict(model_dict)
        if local_rank == 0:
            print("\nSuccessful Load Key:", str(load_key)[:500], "……\nSuccessful Load Key Num:", len(load_key))
            print("\nFail To Load Key:", str(no_load_key)[:500], "……\nFail To Load Key num:", len(no_load_key))

    # Loss logger
    loss_history = None
    if local_rank == 0:
        loss_history = LossHistory(log_dir, model, input_shape=input_shape)

    # AMP scaler
    scaler = None
    if fp16:
        from torch.amp import GradScaler
        scaler = GradScaler("cuda")
    elif torch.__version__ >= '2.0':
        print("Using PyTorch 2.0's built-in mixed precision")

    # Sync BN & DataParallel
    model_train = model.train()
    if sync_bn and ngpus_per_node > 1 and distributed:
        model_train = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model_train)
    elif sync_bn:
        print("Sync_bn is not support in one gpu or not distributed.")

    if Cuda:
        if distributed:
            model_train = model_train.cuda(local_rank)
            model_train = torch.nn.parallel.DistributedDataParallel(model_train, device_ids=[local_rank], find_unused_parameters=True)
        else:
            model_train = torch.nn.DataParallel(model)
            cudnn.benchmark = True
            model_train = model_train.cuda()

    # Dataset
    with open(os.path.join(VOCdevkit_path, "train.txt"), "r") as f:
        train_lines = f.readlines()
    with open(os.path.join(VOCdevkit_path, "val.txt"), "r") as f:
        val_lines = f.readlines()
    num_train = len(train_lines)
    num_val = len(val_lines)

    # Show config
    if local_rank == 0:
        show_config(
            model=model_type,num_classes=num_classes,total_params=total_params,trainable_params=trainable_params, model_path=model_path, input_shape=input_shape,
            Init_Epoch=Init_Epoch, Freeze_Epoch=Freeze_Epoch, UnFreeze_Epoch=UnFreeze_Epoch,
            Freeze_batch_size=Freeze_batch_size, Unfreeze_batch_size=Unfreeze_batch_size,
            Freeze_Train=Freeze_Train, Init_lr=Init_lr, Min_lr=Min_lr,
            optimizer_type=optimizer_type, momentum=momentum, lr_decay_type=lr_decay_type,
            save_period=save_period, save_dir=save_dir, num_workers=num_workers,
            num_train=num_train, num_val=num_val
        )

    # Freeze/Unfreeze logic
    batch_size = Freeze_batch_size if Freeze_Train else Unfreeze_batch_size
    nbs = 16
    lr_limit_max = 1e-4 if optimizer_type == 'adam' else 1e-1
    lr_limit_min = 1e-4 if optimizer_type == 'adam' else 5e-4
    Init_lr_fit = min(max(batch_size / nbs * Init_lr, lr_limit_min), lr_limit_max)
    Min_lr_fit = min(max(batch_size / nbs * Min_lr, lr_limit_min * 1e-2), lr_limit_max * 1e-2)

    # Optimizer
    optimizer = {
        'adam': optim.Adam(model.parameters(), Init_lr_fit, betas=(momentum, 0.999), weight_decay=weight_decay),
        'sgd': optim.SGD(model.parameters(), Init_lr_fit, momentum=momentum, nesterov=True, weight_decay=weight_decay)
    }[optimizer_type]

    # LR scheduler
    lr_scheduler_func = get_lr_scheduler(lr_decay_type, Init_lr_fit, Min_lr_fit, UnFreeze_Epoch)

    # Datasets
    train_dataset = UnetDataset(train_lines, input_shape, num_classes, True, VOCdevkit_path)
    val_dataset = UnetDataset(val_lines, input_shape, num_classes, False, VOCdevkit_path)

    # cls_weights = calculate_class_weights(train_dataset, num_classes=num_classes)
    # cls_weights = np.array(cls_weights, np.float32)
    cls_weights = np.ones([num_classes], np.float32)
    if distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, shuffle=True)
        val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False)
        batch_size = batch_size // ngpus_per_node
        shuffle = False
    else:
        train_sampler = None
        val_sampler = None
        shuffle = True

    gen = DataLoader(train_dataset, shuffle=shuffle, batch_size=batch_size, num_workers=num_workers, pin_memory=True,
                     drop_last=True, collate_fn=unet_dataset_collate, sampler=train_sampler,
                     worker_init_fn=partial(worker_init_fn, rank=rank, seed=seed))
    gen_val = DataLoader(val_dataset, shuffle=shuffle, batch_size=batch_size, num_workers=num_workers, pin_memory=True,
                        drop_last=True, collate_fn=unet_dataset_collate, sampler=val_sampler,
                        worker_init_fn=partial(worker_init_fn, rank=rank, seed=seed))

    # Evaluation callback
    eval_callback = None

    if local_rank == 0 and eval_flag:

        eval_callback = EvalCallback(model, input_shape, num_classes, val_lines, VOCdevkit_path, log_dir, Cuda,
                                    eval_flag=eval_flag, period=eval_period)

    # Start training
    UnFreeze_flag = False
    if Freeze_Train:
        model.freeze_backbone()

    for epoch in range(Init_Epoch, UnFreeze_Epoch):
        if epoch >= Freeze_Epoch and not UnFreeze_flag and Freeze_Train:
            batch_size = Unfreeze_batch_size
            Init_lr_fit = min(max(batch_size / nbs * Init_lr, lr_limit_min), lr_limit_max)
            Min_lr_fit = min(max(batch_size / nbs * Min_lr, lr_limit_min * 1e-2), lr_limit_max * 1e-2)
            lr_scheduler_func = get_lr_scheduler(lr_decay_type, Init_lr_fit, Min_lr_fit, UnFreeze_Epoch)
            model.unfreeze_backbone()
            gen = DataLoader(train_dataset, shuffle=shuffle, batch_size=batch_size, num_workers=num_workers, pin_memory=True,
                             drop_last=True, collate_fn=unet_dataset_collate, sampler=train_sampler,
                             worker_init_fn=partial(worker_init_fn, rank=rank, seed=seed))
            gen_val = DataLoader(val_dataset, shuffle=shuffle, batch_size=batch_size, num_workers=num_workers, pin_memory=True,
                                drop_last=True, collate_fn=unet_dataset_collate, sampler=val_sampler,
                                worker_init_fn=partial(worker_init_fn, rank=rank, seed=seed))
            UnFreeze_flag = True

        if distributed:
            train_sampler.set_epoch(epoch)

        set_optimizer_lr(optimizer, lr_scheduler_func, epoch)
        fit_one_epoch(model_train, model, loss_history, eval_callback, optimizer, epoch,
                      num_train // batch_size, num_val // batch_size,
                      gen, gen_val, UnFreeze_Epoch, Cuda,
                      dice_loss, focal_loss, edge_loss, cls_weights, num_classes, fp16, scaler,
                      save_period, log_dir, local_rank)

        if distributed:
            dist.barrier()

    if local_rank == 0:
        loss_history.writer.close()
