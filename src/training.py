import torch
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

import numpy as np
import utils
from functools import partial


def train_epoch(
        epoch,
        data_loader,
        model,
        criterion,
        optimizer,
        device,
        current_lr,
        epoch_logger,
        batch_logger,
        tb_writer=None,
        distributed=False,
        mixup=0.0
        ):
    print('train at epoch {}'.format(epoch))

    binary = True if model.module.out.out_features == 1 else False

    model.train()

    batch_time = utils.AverageMeter()
    data_time = utils.AverageMeter()
    losses = utils.AverageMeter()

    end_time = time.time()
    outputs_list = []
    probs_list = []
    if mixup:
        targets_a_list = []
        targets_b_list = []
        lam = np.random.beta(1, 1)
    else:
        targets_list = []
    for i, (inputs, targets) in enumerate(data_loader):
        data_time.update(time.time() - end_time)

        if mixup:
            inputs, targets_a, targets_b = utils.mixup_data(
                inputs, targets, lam, mixup, device)

        outputs = model(inputs)
        probs = torch.sigmoid(outputs)
        
        if mixup:
            loss = utils.mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
            targets_a_list.append(targets_a)
            targets_b_list.append(targets_b)
        else:
            if binary:
                targets = targets.to(device, non_blocking=True).view(-1, 1).float()
                loss = criterion(outputs, targets)
            else:
                targets = targets.to(device, non_blocking=True).float()
                loss = criterion(outputs, targets)
            
            targets_list.append(targets)
        outputs_list.append(outputs)
        probs_list.append(probs)

        losses.update(loss.item(), outputs.size(0))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_time.update(time.time() - end_time)
        end_time = time.time()

        if batch_logger is not None:
            batch_logger.log({
                'epoch': epoch,
                'batch': i + 1,
                'iter': (epoch - 1) * len(data_loader) + (i + 1),
                'loss': losses.val,
                'lr': current_lr
            })

        print(
            'Epoch: [{0}][{1}/{2}]\t'
            'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
            'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
            'Loss {loss.val:.4f} ({loss.avg:.4f})\t'.format(
                epoch,
                i + 1,
                len(data_loader),
                batch_time=batch_time,
                data_time=data_time,
                loss=losses)
            )
        # print(
        #     'Data Timer: loading_time {loading:.3f}\t'
        #     'rotation_time {rotation:.3f}\t'
        #     'transform_time {transform:.3f}\t'
        #     'total_time {total:.3f}'.format(
        #         loading = data_loader.dataset.data_timer["loading_time"],
        #         rotation = data_loader.dataset.data_timer["rotation_time"],
        #         transform = data_loader.dataset.data_timer["transform_time"],
        #         total = data_loader.dataset.data_timer["total_time"])
        #     )
        # data_loader.dataset.reset_timer()
    
    with torch.no_grad():
        outputs_all = torch.cat(outputs_list, dim=0)
        probs_all = torch.cat(probs_list, dim=0)
        if mixup:
            targets_a_all = torch.cat(targets_a_list, dim=0)
            targets_b_all = torch.cat(targets_b_list, dim=0)
            
            _, pred_label_all = probs_all.topk(1, 1, largest=True, sorted=True)
            pred_label_all = F.one_hot(pred_label_all.squeeze(), targets_a_all.size(1))

            acc, f1, _, g1 = utils.mixup_criterion(
                partial(utils.compute_beta_score, beta=1, num_classes=targets_a_all.size(1)), 
                pred_label_all.cpu().detach().numpy(), 
                targets_a_all.cpu().numpy(), 
                targets_b_all.cpu().numpy(), 
                lam)
            auroc, auprc = utils.mixup_criterion(
                partial(utils.compute_auc, num_classes=targets_a_all.size(1)), 
                probs_all.cpu().detach().numpy(), 
                targets_a_all.cpu().numpy(), 
                targets_b_all.cpu().numpy(), 
                lam)
        else:
            targets_all = torch.cat(targets_list, dim=0)
            if binary:
                _, _, f1, threshold = utils.calculate_precision_and_recall_binary(probs_all, targets_all)
                auroc = utils.calculate_auroc_binary(probs_all, targets_all)
                auprc = utils.calculate_auprc_binary(probs_all, targets_all)
                acc = utils.calculate_accuracy_binary(probs_all, targets_all, threshold, balanced=True)
            else:
                _, pred_label_all = probs_all.topk(1, 1, largest=True, sorted=True)
                pred_label_all = F.one_hot(pred_label_all.squeeze(), 3)

                acc, f1, _, g1 = utils.compute_beta_score(
                    pred_label_all.cpu().detach().numpy(), 
                    targets_all.cpu().numpy(), 
                    1, 
                    targets_all.size(1))
                auroc, auprc = utils.compute_auc(
                    probs_all.cpu().detach().numpy(), 
                    targets_all.cpu().numpy(), 
                    targets_all.size(1))

    if distributed:
        loss_sum = torch.tensor([losses.sum],
                                dtype=torch.float32,
                                device=device)
        loss_count = torch.tensor([losses.count],
                                  dtype=torch.float32,
                                  device=device)

        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(loss_count, op=dist.ReduceOp.SUM)

        losses.avg = loss_sum.item() / loss_count.item()

    if epoch_logger is not None:
        epoch_logger.log({
            'epoch': epoch,
            'loss': losses.avg,
            'acc': acc,
            'f1': f1,
            'auroc': auroc,
            'auprc': auprc,
            'lr': current_lr
        })

    if tb_writer is not None:
        tb_writer.add_scalar('train/loss', losses.avg, epoch)
        tb_writer.add_scalar('train/acc', acc, epoch)
        tb_writer.add_scalar('train/f1', f1, epoch)
        tb_writer.add_scalar('train/auroc', auroc, epoch)
        tb_writer.add_scalar('train/auprc', auprc, epoch)
        tb_writer.add_scalar('train/lr', current_lr, epoch)