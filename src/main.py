from pathlib import Path
import json
import random
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss, BCEWithLogitsLoss
from util.focal_loss import SigmoidFocalLoss
from torch.optim import SGD, RMSprop, Adam, lr_scheduler
import torch.multiprocessing as mp
import torch.distributed as dist
from torch.backends import cudnn

from opts import parse_opts
from model import (
    generate_model,
    load_pretrained_model,
    load_submodels,
    make_data_parallel,
    get_fine_tuning_parameters,
)
from spatial_transforms import (
    Compose,
    Normalize,
    PadToSize,
    Resize,
    RandomHorizontalFlip,
    ArrayToTensor,
    ScaleValue,
    PickFirstChannels,
    Rotates,
)
from dataset import (
    get_mean_std,
    get_training_data,
    get_validation_data,
    get_inference_data,
    binarize_label,
)
from utils import (
    Logger,
    SaveBestModel,
    EarlyStopping,
    worker_init_fn,
    get_lr,
    save_checkpoint,
)
from training import train_epoch
from validation import val_epoch
import inference
from functools import partial


def json_serial(obj):
    if isinstance(obj, Path):
        return str(obj)


def get_opt():
    opt = parse_opts()

    opt.n_submodels = opt.n_image_models + opt.n_table_models

    if opt.root_path is not None:
        opt.image_path = opt.root_path / opt.image_path
        opt.annotation_path = opt.root_path / opt.annotation_path
        opt.result_path = opt.root_path / opt.result_path
        if opt.resume_path is not None:
            opt.resume_path = opt.root_path / opt.resume_path
        if opt.submodels_path is not None:
            for i in range(len(opt.submodels_path)):
                opt.submodels_path[i] = opt.root_path / Path(opt.submodels_path[i])
        if opt.pretrain_path is not None:
            opt.pretrain_path = opt.root_path / opt.pretrain_path
        opt.table_path = [opt.root_path / p for p in opt.table_path]

    if opt.pretrain_path is not None:
        opt.n_finetune_classes = opt.n_classes
        opt.n_classes = opt.n_pretrain_classes

    if opt.output_topk <= 0:
        opt.output_topk = opt.n_classes

    if opt.inference_batch_size == 0:
        opt.inference_batch_size = opt.batch_size

    opt.begin_epoch = 1
    opt.mean, opt.std = get_mean_std(opt.value_scale, dataset=opt.dataset_stats)
    opt.n_input_channels = []
    for i in opt.input_type:
        if i == "gray":
            opt.n_input_channels.append(1)
        elif i == "graynmask":
            opt.n_input_channels.append(2)

    if opt.distributed:
        opt.dist_rank = int(os.environ["OMPI_COMM_WORLD_RANK"])

        if opt.dist_rank == 0:
            print(opt)
            with (opt.result_path / "opts.json").open("w") as opt_file:
                json.dump(vars(opt), opt_file, default=json_serial)
    else:
        print(opt)
        with (opt.result_path / "opts.json").open("w") as opt_file:
            json.dump(vars(opt), opt_file, default=json_serial)

    return opt


def resume_model(resume_path, model):
    print("loading checkpoint {} model".format(resume_path))
    checkpoint = torch.load(resume_path, map_location="cpu")
    # assert arch == checkpoint['arch']

    if hasattr(model, "module"):
        model.module.load_state_dict(checkpoint["state_dict"])
    else:
        model.load_state_dict(checkpoint["state_dict"])

    return model


def resume_train_utils(resume_path, begin_epoch, optimizer, scheduler):
    print("loading checkpoint {} train utils".format(resume_path))
    checkpoint = torch.load(resume_path, map_location="cpu")

    begin_epoch = checkpoint["epoch"] + 1
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])

    return begin_epoch, optimizer, scheduler


def get_normalize_method(mean, std, no_mean_norm, no_std_norm, dim=3):
    if no_mean_norm:
        if no_std_norm:
            return Normalize([0 for _ in range(dim)], [1 for _ in range(dim)])
        else:
            return Normalize([0 for _ in range(dim)], std)
    else:
        if no_std_norm:
            return Normalize(mean, [1 for _ in range(dim)])
        else:
            return Normalize(mean, std)


def get_train_utils(opt, model_parameters):
    spatial_transform = []
    normalize = get_normalize_method(
        opt.mean, opt.std, opt.no_mean_norm, opt.no_std_norm, opt.dim
    )
    if not opt.padding:
        spatial_transform.append(Resize(opt.sample_size))
    if opt.hflip:
        spatial_transform.append(RandomHorizontalFlip())
    if opt.rotate:
        spatial_transform.append(Rotates())
    spatial_transform.append(ArrayToTensor())
    if opt.padding:
        spatial_transform.append(PadToSize(target_size=opt.sample_size))
    spatial_transform.append(ScaleValue(opt.value_scale))
    spatial_transform.append(normalize)
    spatial_transform = Compose(spatial_transform)

    if opt.n_classes == 1:
        target_transform = partial(binarize_label, [1], [0])
    else:
        target_transform = partial(F.one_hot, num_classes=opt.n_classes)

    train_data = get_training_data(
        opt.image_path,
        opt.annotation_path,
        opt.table_path,
        opt.dataset,
        opt.input_type,
        opt.block_input,
        spatial_transform,
        target_transform,
        opt.normalize_table_data,
    )
    if opt.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_data)
    else:
        train_sampler = None
    if opt.balanced_sampling:
        weights = [
            train_data.pos_weight if sample[1] else torch.tensor(1)
            for sample in train_data
        ]
        train_sampler = torch.utils.data.WeightedRandomSampler(weights, len(weights))
    train_loader = torch.utils.data.DataLoader(
        train_data,
        batch_size=opt.batch_size,
        shuffle=(train_sampler is None),
        num_workers=opt.n_threads,
        pin_memory=True,
        sampler=train_sampler,
        worker_init_fn=worker_init_fn,
    )

    if opt.is_master_node:
        train_logger = Logger(
            opt.result_path / "train.log",
            ["epoch", "loss", "acc", "f1", "auroc", "auprc", "lr"],
        )
        train_batch_logger = Logger(
            opt.result_path / "train_batch.log",
            ["epoch", "batch", "iter", "loss", "lr"],
        )
    else:
        train_logger = None
        train_batch_logger = None

    if opt.nesterov:
        dampening = 0
    else:
        dampening = opt.dampening
    assert opt.optimizer in ["sgd", "rmsprop", "adam"]
    if opt.optimizer == "sgd":
        optimizer = SGD(
            model_parameters,
            lr=opt.learning_rate,
            momentum=opt.momentum,
            dampening=dampening,
            weight_decay=opt.weight_decay,
            nesterov=opt.nesterov,
        )
    if opt.optimizer == "rmsprop":
        optimizer = RMSprop(
            model_parameters,
            lr=opt.learning_rate,
            momentum=opt.momentum,
            weight_decay=opt.weight_decay,
        )
    if opt.optimizer == "adam":
        optimizer = Adam(
            model_parameters, lr=opt.learning_rate, weight_decay=opt.weight_decay
        )

    assert opt.lr_scheduler in ["plateau", "multistep", "cosine"]
    assert not (opt.lr_scheduler == "plateau" and opt.no_val)
    if opt.lr_scheduler == "plateau":
        scheduler = lr_scheduler.ReduceLROnPlateau(
            optimizer,
            "min",
            patience=opt.plateau_patience,
            cooldown=3,
            min_lr=opt.learning_rate * 1e-3,
        )
    elif opt.lr_scheduler == "multistep":
        scheduler = lr_scheduler.MultiStepLR(optimizer, opt.multistep_milestones)
    else:
        scheduler = lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, opt.T_0, opt.T_multi
        )

    return (
        train_loader,
        train_sampler,
        train_logger,
        train_batch_logger,
        optimizer,
        scheduler,
    )


def get_val_utils(opt):
    normalize = get_normalize_method(
        opt.mean, opt.std, opt.no_mean_norm, opt.no_std_norm, opt.dim
    )
    spatial_transform = []
    if not opt.padding:
        spatial_transform.append(Resize(opt.sample_size))
    spatial_transform.append(ArrayToTensor())
    if opt.padding:
        spatial_transform.append(PadToSize(target_size=opt.sample_size))
    spatial_transform.extend([ScaleValue(opt.value_scale), normalize])
    spatial_transform = Compose(spatial_transform)

    if opt.n_classes == 1:
        target_transform = partial(binarize_label, [1], [0])
    else:
        target_transform = partial(F.one_hot, num_classes=opt.n_classes)

    val_data = get_validation_data(
        opt.image_path,
        opt.annotation_path,
        opt.table_path,
        opt.dataset,
        opt.input_type,
        opt.block_input,
        spatial_transform,
        target_transform,
        opt.normalize_table_data,
    )
    if opt.distributed:
        val_sampler = torch.utils.data.distributed.DistributedSampler(
            val_data, shuffle=False
        )
    else:
        val_sampler = None
    val_loader = torch.utils.data.DataLoader(
        val_data,
        batch_size=(opt.batch_size // opt.n_val_samples),
        shuffle=False,
        num_workers=opt.n_threads,
        pin_memory=True,
        sampler=val_sampler,
        worker_init_fn=worker_init_fn,
    )

    if opt.is_master_node:
        val_logger = Logger(
            opt.result_path / "val.log",
            ["epoch", "loss", "acc", "f1", "auroc", "auprc"],
        )
    else:
        val_logger = None

    return val_loader, val_logger


def get_inference_utils(opt):
    normalize = get_normalize_method(
        opt.mean, opt.std, opt.no_mean_norm, opt.no_std_norm, opt.dim
    )
    spatial_transform = []
    if not opt.padding:
        spatial_transform.append(Resize(opt.sample_size))
    spatial_transform.append(ArrayToTensor())
    if opt.padding:
        spatial_transform.append(PadToSize(target_size=opt.sample_size))
    spatial_transform.extend([ScaleValue(opt.value_scale), normalize])
    spatial_transform = Compose(spatial_transform)

    if opt.n_classes == 1:
        target_transform = partial(binarize_label, [1], [0])
    else:
        target_transform = partial(F.one_hot, num_classes=opt.n_classes)

    inference_data = get_inference_data(
        opt.image_path,
        opt.annotation_path,
        opt.table_path,
        opt.dataset,
        opt.input_type,
        opt.inference_subset,
        opt.block_input,
        spatial_transform,
        target_transform,
        opt.normalize_table_data,
    )

    inference_loader = torch.utils.data.DataLoader(
        inference_data,
        batch_size=opt.inference_batch_size,
        shuffle=False,
        num_workers=opt.n_threads,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
    )

    if opt.is_master_node and opt.test:
        test_logger = Logger(
            opt.result_path / "test.log",
            ["epoch", "loss", "acc", "f1", "auroc", "auprc"],
        )
        return inference_loader, test_logger

    return inference_loader, inference_data.class_names


def main_worker(index, opt):
    random.seed(opt.manual_seed)
    np.random.seed(opt.manual_seed)
    torch.manual_seed(opt.manual_seed)

    if index >= 0 and opt.device.type == "cuda":
        opt.device = torch.device(f"cuda:{index}")

    if opt.distributed:
        opt.dist_rank = opt.dist_rank * opt.ngpus_per_node + index
        dist.init_process_group(
            backend="nccl",
            init_method=opt.dist_url,
            world_size=opt.world_size,
            rank=opt.dist_rank,
        )
        opt.batch_size = int(opt.batch_size / opt.ngpus_per_node)
        opt.n_threads = int(
            (opt.n_threads + opt.ngpus_per_node - 1) / opt.ngpus_per_node
        )
    opt.is_master_node = not opt.distributed or opt.dist_rank == 0

    model = generate_model(opt)
    if opt.batchnorm_sync:
        assert opt.distributed, "SyncBatchNorm only supports DistributedDataParallel."
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    if opt.pretrain_path:
        model = load_pretrained_model(model, opt.pretrain_path, opt.n_finetune_classes)
    if opt.submodels_path:
        model = load_submodels(model, opt.submodels_path)
    if opt.resume_path is not None:
        model = resume_model(opt.resume_path, model)
    model = make_data_parallel(model, opt.distributed, opt.device)

    if opt.pretrain_path:
        parameters = get_fine_tuning_parameters(model, opt.ft_begin_module)
    else:
        parameters = model.parameters()

    if opt.is_master_node:
        print(model)

    if not opt.no_train:
        (
            train_loader,
            train_sampler,
            train_logger,
            train_batch_logger,
            optimizer,
            scheduler,
        ) = get_train_utils(opt, parameters)
        if opt.resume_path is not None and not opt.fresh_optim:
            opt.begin_epoch, optimizer, scheduler = resume_train_utils(
                opt.resume_path, opt.begin_epoch, optimizer, scheduler
            )
            if opt.overwrite_milestones:
                scheduler.milestones = opt.multistep_milestones

    if not opt.no_val:
        val_loader, val_logger = get_val_utils(opt)
        save_best_loss_val = SaveBestModel(
            "loss",
            opt.result_path,
            "val",
            save_max=False,
            save_submodels=opt.save_submodels,
        )
        save_best_auroc_val = SaveBestModel(
            "auroc",
            opt.result_path,
            "val",
            save_max=True,
            save_submodels=opt.save_submodels,
        )
        save_best_acc_val = SaveBestModel(
            "acc",
            opt.result_path,
            "val",
            save_max=True,
            save_submodels=opt.save_submodels,
        )
        if opt.early_stop:
            early_stopping_loss_val = EarlyStopping(
                patience=opt.early_stop_patience, save_max=False
            )
    if opt.test:
        test_loader, test_logger = get_inference_utils(opt)

    if opt.tensorboard and opt.is_master_node:
        from torch.utils.tensorboard import SummaryWriter

        if opt.begin_epoch == 1:
            tb_writer = SummaryWriter(log_dir=opt.result_path)
        else:
            tb_writer = SummaryWriter(
                log_dir=opt.result_path, purge_step=opt.begin_epoch
            )
    else:
        tb_writer = None

    if not opt.no_train:
        if opt.n_classes == 1:
            assert opt.loss in ["crossentropy", "focal"]
            if opt.loss == "crossentropy":
                criterion = BCEWithLogitsLoss()
                if not opt.balanced_sampling:
                    criterion.pos_weight = torch.tensor(
                        train_loader.dataset.class_sample_num[0]
                        / train_loader.dataset.class_sample_num[1]
                    )
            elif opt.loss == "focal":
                criterion = SigmoidFocalLoss(
                    alpha=0.5, gamma=opt.focal_gamma, reduction="mean"
                )
                if not opt.balanced_sampling:
                    criterion.alpha = torch.tensor(
                        train_loader.dataset.class_sample_num[0]
                        / len(train_loader.dataset)
                    )
        else:
            assert opt.n_classes > 1
            criterion = CrossEntropyLoss()
            if not opt.balanced_sampling:
                criterion.weight = torch.tensor(
                    [
                        len(train_loader.dataset)
                        / train_loader.dataset.class_sample_num[i]
                        / opt.n_classes
                        for i in range(opt.n_classes)
                    ]
                )
        criterion = criterion.to(opt.device)

    prev_val_loss = None
    for i in range(opt.begin_epoch, opt.n_epochs + 1):
        if not opt.no_train:
            if opt.distributed:
                train_sampler.set_epoch(i)
            current_lr = get_lr(optimizer)
            train_epoch(
                i,
                train_loader,
                model,
                criterion,
                optimizer,
                opt.device,
                current_lr,
                train_logger,
                train_batch_logger,
                tb_writer,
                opt.distributed,
                opt.mixup,
            )

            if i % opt.checkpoint == 0 and opt.is_master_node:
                save_file_path = opt.result_path / "save_{}.pth".format(i)
                save_checkpoint(
                    save_file_path, i, model, optimizer, scheduler, opt.save_submodels
                )

        if not opt.no_val:
            prev_val_loss = val_epoch(
                i,
                val_loader,
                model,
                criterion,
                opt.device,
                val_logger,
                tb_writer,
                opt.distributed,
            )
            val_results = val_logger.read_row()
            save_best_loss_val(val_results["loss"], i, model, optimizer, scheduler)
            save_best_auroc_val(val_results["auroc"], i, model, optimizer, scheduler)
            save_best_acc_val(val_results["acc"], i, model, optimizer, scheduler)
            if opt.early_stop:
                early_stopping_loss_val(val_results["loss"])

        if opt.test:
            inference.test_epoch(
                i,
                test_loader,
                model,
                criterion,
                opt.device,
                test_logger,
                tb_writer,
                opt.distributed,
            )
            test_results = test_logger.read_row()

        if not opt.no_train and (
            opt.lr_scheduler == "multistep" or opt.lr_scheduler == "cosine"
        ):
            scheduler.step()
        elif not opt.no_train and opt.lr_scheduler == "plateau":
            scheduler.step(prev_val_loss)

        if opt.early_stop:
            if early_stopping_loss_val.stop:
                # save last model
                save_file_path = opt.result_path / "save_{}.pth".format(i)
                save_checkpoint(
                    save_file_path, i, model, optimizer, scheduler, opt.save_submodels
                )
                print("Early stopping")
                break

    if opt.inference:
        inference_loader, inference_class_names = get_inference_utils(opt)
        inference_result_path = opt.result_path / "inference_{}.json".format(
            opt.inference_subset
        )

        inference.inference(
            inference_loader,
            model,
            inference_result_path,
            inference_class_names,
            opt.inference_no_average,
            opt.output_topk,
            tb_writer,
            opt.write_embeddings,
        )


if __name__ == "__main__":
    opt = get_opt()

    opt.device = torch.device("cpu" if opt.no_cuda else "cuda")
    if not opt.no_cuda:
        cudnn.benchmark = True

    opt.ngpus_per_node = torch.cuda.device_count()
    if opt.distributed:
        opt.world_size = opt.ngpus_per_node * opt.world_size
        mp.spawn(main_worker, nprocs=opt.ngpus_per_node, args=(opt,))
    else:
        main_worker(-1, opt)
