import torch
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

import utils


def val_epoch(
        epoch,
        data_loader,
        model,
        criterion,
        device,
        logger,
        tb_writer=None,
        distributed=False
        ):
    print('validation at epoch {}'.format(epoch))

    binary = True if model.module.out.out_features == 1 else False
    
    model.eval()

    batch_time = utils.AverageMeter()
    data_time = utils.AverageMeter()
    losses = utils.AverageMeter()

    end_time = time.time()

    with torch.no_grad():
        outputs_list = []
        probs_list = []
        targets_list = []
        for i, (inputs, targets) in enumerate(data_loader):
            data_time.update(time.time() - end_time)

            outputs = model(inputs)
            if binary:
                targets = targets.to(device, non_blocking=True).view(-1, 1).float()
                probs = torch.sigmoid(outputs)
                loss = criterion(outputs, targets)
            else:
                targets = targets.to(device, non_blocking=True).float()
                probs = torch.softmax(outputs, dim=-1)
                loss = criterion(outputs, targets)
            targets_list.append(targets)
            outputs_list.append(outputs)
            probs_list.append(probs)

            losses.update(loss.item(), outputs.size(0))

            batch_time.update(time.time() - end_time)
            end_time = time.time()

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

        outputs_all = torch.cat(outputs_list, dim=0)
        probs_all = torch.cat(probs_list, dim=0)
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

    if logger is not None:
        logger.log({
            'epoch': epoch,
            'loss': losses.avg,
            'acc': acc,
            'f1': f1,
            'auroc': auroc,
            'auprc': auprc,
        })

    if tb_writer is not None:
        tb_writer.add_scalar('val/loss', losses.avg, epoch)
        tb_writer.add_scalar('val/acc', acc, epoch)
        tb_writer.add_scalar('val/f1', f1, epoch)
        tb_writer.add_scalar('val/auroc', auroc, epoch)
        tb_writer.add_scalar('val/auprc', auprc, epoch)

    return losses.avg
