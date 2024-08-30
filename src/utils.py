import os
import csv
import random
from functools import partialmethod
import torch
import torch.nn.functional as F
from torch.autograd import Variable
import numpy as np
from pandas import read_csv
from sklearn.metrics import (
    precision_recall_fscore_support,
    precision_recall_curve,
    roc_auc_score,
    balanced_accuracy_score,
    accuracy_score,
    roc_curve,
    auc,
    precision_recall_curve,
)


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class Logger(object):

    def __init__(self, path, header):
        self.log_file = path.open("w")
        self.logger = csv.writer(self.log_file, delimiter="\t")

        self.logger.writerow(header)
        self.header = header

    def __del(self):
        self.log_file.close()

    def log(self, values):
        write_values = []
        for col in self.header:
            assert col in values
            write_values.append(values[col])

        self.logger.writerow(write_values)
        self.log_file.flush()

    def read_row(self, row_id=-1):
        # reader = csv.reader(self.log_file, delimiter='\t')
        log = read_csv(self.log_file.name, delimiter="\t")
        if row_id < 0:
            row_id = len(log) + row_id
        return log.iloc[row_id]


def calculate_accuracy(outputs, targets):
    with torch.no_grad():
        batch_size = targets.size(0)

        _, pred = outputs.topk(1, 1, largest=True, sorted=True)
        pred = pred.t()
        correct = pred.eq(targets.view(1, -1))
        n_correct_elems = correct.float().sum().item()

        return n_correct_elems / batch_size


def calculate_accuracy_binary(outputs, targets, threshold=0.5, balanced=False):
    with torch.no_grad():
        pred = torch.where(outputs > threshold, 1, 0)
        # pred = pred.t()
        if balanced:
            acc = balanced_accuracy_score(
                targets.view(-1, 1).cpu().numpy(), pred.cpu().numpy()
            )
        else:
            acc = accuracy_score(targets.view(-1, 1).cpu().numpy(), pred.cpu().numpy())

        return acc


def calculate_precision_and_recall(outputs, targets, pos_label=1):
    with torch.no_grad():
        _, pred = outputs.topk(1, 1, largest=True, sorted=True)
        precision, recall, f1, _ = precision_recall_fscore_support(
            targets.view(-1, 1).cpu().numpy(), pred.cpu().numpy()
        )

        return precision[pos_label], recall[pos_label], f1[pos_label]


def calculate_precision_and_recall_binary(outputs, targets, pos_label=1):
    with torch.no_grad():
        precisions, recalls, thresholds = precision_recall_curve(
            targets.view(-1, 1).cpu().numpy(),
            outputs.cpu().numpy(),
            pos_label=pos_label,
        )
        f1s = 2 * precisions * recalls / (precisions + recalls + 0.001)
        optimal_index = np.argmax(f1s)
        precision = precisions[optimal_index]
        recall = recalls[optimal_index]
        f1 = f1s[optimal_index]
        threshold = thresholds[optimal_index]
        # pred = torch.where(outputs>0.5, 1, 0)
        # precision, recall, f1, _ = precision_recall_fscore_support(
        #     targets.view(-1, 1).cpu().numpy(),
        #     pred.cpu().numpy(),
        #     pos_label=pos_label,
        #     average='binary',
        #     zero_division=0)

        return precision, recall, f1, threshold


def calculate_auc(outputs, targets):
    with torch.no_grad():
        auc = roc_auc_score(
            targets.cpu().numpy(), outputs.detach().cpu().numpy(), multi_class="ovo"
        )

        return auc


def calculate_auroc_binary(outputs, targets, pos_label=1):
    with torch.no_grad():
        auroc = roc_auc_score(targets.view(-1, 1).cpu().numpy(), outputs.cpu().numpy())

        return auroc


def calculate_auprc_binary(outputs, targets, pos_label=1):
    with torch.no_grad():
        # precisions, recalls, _ = precision_recall_curve(
        #     targets.view(-1, 1).cpu().numpy(),
        #     outputs.cpu().numpy(),
        #     pos_label=pos_label)
        # auprc = auc(precisions, recalls)
        auprc = compute_auc(outputs.cpu().numpy(), targets.view(-1, 1).cpu().numpy(), 1)

        return auprc[1]


def plot_roc(outputs, targets, filename="roc.png"):
    with torch.no_grad():
        fpr, tpr, _ = roc_curve(
            targets.view(-1, 1).cpu().numpy(), outputs.cpu().numpy()
        )
        roc_auc = auc(fpr, tpr)

        import matplotlib.pyplot as plt

        plt.figure()
        lw = 2
        plt.plot(
            fpr,
            tpr,
            color="darkorange",
            lw=lw,
            label="ROC curve (area = %0.2f)" % roc_auc,
        )
        plt.plot([0, 1], [0, 1], color="black", lw=lw, linestyle="--")
        plt.axis("square")
        plt.xlim([0.0, 1.05])
        plt.ylim([0.0, 1.0])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("Receiver operating characteristic curve")
        plt.legend(loc="lower right")
        plt.savefig(filename)


def save_roc_data(outputs, targets, filename):
    with torch.no_grad():
        fpr, tpr, _ = roc_curve(
            targets.view(-1, 1).cpu().numpy(), outputs.cpu().numpy()
        )
        fprtpr = np.concatenate([fpr[None, :], tpr[None, :]])
        np.save(filename, fprtpr)


def worker_init_fn(worker_id):
    torch_seed = torch.initial_seed()

    random.seed(torch_seed + worker_id)

    if torch_seed >= 2**32:
        torch_seed = torch_seed % 2**32
    np.random.seed(torch_seed + worker_id)


def get_lr(optimizer):
    lrs = []
    for param_group in optimizer.param_groups:
        lr = float(param_group["lr"])
        lrs.append(lr)

    return max(lrs)


def partialclass(cls, *args, **kwargs):

    class PartialClass(cls):
        __init__ = partialmethod(cls.__init__, *args, **kwargs)

    return PartialClass


def select_n_random(dataset, n=50):
    """
    Selects n random datapoints and their corresponding labels from a dataset
    """
    perm = np.random.RandomState(seed=42).permutation(len(dataset))
    return torch.utils.data.Subset(dataset, perm[:n])


def mixup_data(x, y, lam, mixup, device):
    """Returns mixed inputs, pairs of targets"""

    batch_size = y.size()[0]
    mixup_size = int(batch_size * mixup)
    rand_index = torch.randperm(batch_size)
    index = torch.cat(
        [torch.tensor(list(range(batch_size - mixup_size))), rand_index[:mixup_size]]
    )

    if isinstance(x, list):
        mixed_x = [Variable(lam * x_i + (1 - lam) * x_i) for x_i in x]
    else:
        mixed_x = Variable(lam * x + (1 - lam) * x)
    y_a, y_b = y.to(device).float(), y[index].to(device).float()
    y_a, y_b = map(Variable, (y_a, y_b))

    return mixed_x, y_a, y_b


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    results_a = criterion(pred, y_a)
    results_b = criterion(pred, y_b)

    if type(results_a) is tuple:
        return (
            lam * results_a[i] + (1 - lam) * results_b[i] for i in range(len(results_a))
        )
    else:
        return lam * results_a + (1 - lam) * results_b


# The compute_beta_score function computes the Fbeta-measure given an specific beta value
# and the G value define at the begining of the file.
#
# Inputs:
#   'labels' are the true classes of the recording
#
#   'output' are the output classes of your model
#
#   'beta' is the weight
#
# Outputs:
#
# fbeta_measure, Fbeta measure given an specific beta
# Gbeta_measure, Generalization of the Jaccard measure with a beta weigth
#
def compute_beta_score(output, labels, beta, num_classes, check_errors=True):

    # Check inputs for errors.
    if check_errors:
        if len(output) != len(labels):
            raise Exception("Numbers of outputs and labels must be the same.")

    # Populate contingency table.
    num_recordings = len(labels)

    fbeta_l = np.zeros(num_classes)
    gbeta_l = np.zeros(num_classes)
    fmeasure_l = np.zeros(num_classes)
    accuracy_l = np.zeros(num_classes)

    f_beta = 0
    g_beta = 0
    f_measure = 0
    accuracy = 0

    # Weight function
    C_l = np.ones(num_classes)

    for j in range(num_classes):
        tp = 0
        fp = 0
        fn = 0
        tn = 0

        for i in range(num_recordings):

            num_labels = np.sum(labels[i])

            if labels[i][j] and output[i][j]:
                tp += 1 / num_labels
            elif not labels[i][j] and output[i][j]:
                fp += 1 / num_labels
            elif labels[i][j] and not output[i][j]:
                fn += 1 / num_labels
            elif not labels[i][j] and not output[i][j]:
                tn += 1 / num_labels

        # Summarize contingency table.
        if (1 + beta**2) * tp + (fn * beta**2) + fp:
            fbeta_l[j] = float((1 + beta**2) * tp) / float(
                ((1 + beta**2) * tp) + (fn * beta**2) + fp
            )
        else:
            fbeta_l[j] = 1.0

        if tp + fp + beta * fn:
            gbeta_l[j] = float(tp) / float(tp + fp + beta * fn)
        else:
            gbeta_l[j] = 1.0

        if tp + fp + fn + tn:
            sensitivity = float(tp) / float((tp + fn))
            specificity = float(tn) / float((tn + fp))
            accuracy_l[j] = (sensitivity + specificity) / 2
        else:
            accuracy_l[j] = 1.0

        if 2 * tp + fp + fn:
            fmeasure_l[j] = float(2 * tp) / float(2 * tp + fp + fn)
        else:
            fmeasure_l[j] = 1.0

    for i in range(num_classes):
        f_beta += fbeta_l[i] * C_l[i]
        g_beta += gbeta_l[i] * C_l[i]
        f_measure += fmeasure_l[i] * C_l[i]
        accuracy += accuracy_l[i] * C_l[i]

    f_beta = float(f_beta) / float(num_classes)
    g_beta = float(g_beta) / float(num_classes)
    f_measure = float(f_measure) / float(num_classes)
    accuracy = float(accuracy) / float(num_classes)

    return accuracy, f_measure, f_beta, g_beta


# The compute_auc function computes AUROC and AUPRC as well as other summary
# statistics (TP, FP, FN, TN, TPR, TNR, PPV, NPV, etc.) that can be exposed
# from this function.
#
# Inputs:
#   'labels' are the true classes of the recording
#
#   'output' are the output classes of your model
#
#   'beta' is the weight
#
#
# Outputs:
#   'auroc' is a scalar that gives the AUROC of the algorithm using its
#   output probabilities, where specificity is interpolated for intermediate
#   sensitivity values.
#
#   'auprc' is a scalar that gives the AUPRC of the algorithm using its
#   output probabilities, where precision is a piecewise constant function of
#   recall.
#
def compute_auc(probabilities, labels, num_classes, check_errors=True):

    # Check inputs for errors.
    if check_errors:
        if len(labels) != len(probabilities):
            raise Exception("Numbers of outputs and labels must be the same.")

    find_NaNs = np.isnan(probabilities)
    probabilities[find_NaNs] = 0

    auroc_l = np.zeros(num_classes)
    auprc_l = np.zeros(num_classes)

    auroc = 0
    auprc = 0

    # Weight function - this will change
    C_l = np.ones(num_classes)

    # Populate contingency table.
    num_recordings = len(labels)

    for k in range(num_classes):

        # Find probabilities thresholds.
        thresholds = np.unique(probabilities[:, k])[::-1]
        if thresholds[0] != 1:
            thresholds = np.insert(thresholds, 0, 1)
        if thresholds[-1] == 0:
            thresholds = thresholds[:-1]

        m = len(thresholds)

        # Populate contingency table across probabilities thresholds.
        tp = np.zeros(m)
        fp = np.zeros(m)
        fn = np.zeros(m)
        tn = np.zeros(m)

        # Find indices that sort the predicted probabilities from largest to
        # smallest.
        idx = np.argsort(probabilities[:, k])[::-1]

        i = 0
        for j in range(m):
            # Initialize contingency table for j-th probabilities threshold.
            if j == 0:
                tp[j] = 0
                fp[j] = 0
                fn[j] = np.sum(labels[:, k])
                tn[j] = num_recordings - fn[j]
            else:
                tp[j] = tp[j - 1]
                fp[j] = fp[j - 1]
                fn[j] = fn[j - 1]
                tn[j] = tn[j - 1]
            # Update contingency table for i-th largest predicted probability.
            while i < num_recordings and probabilities[idx[i], k] >= thresholds[j]:
                if labels[idx[i], k]:
                    tp[j] += 1
                    fn[j] -= 1
                else:
                    fp[j] += 1
                    tn[j] -= 1
                i += 1

        # Summarize contingency table.
        tpr = np.zeros(m)
        tnr = np.zeros(m)
        ppv = np.zeros(m)
        npv = np.zeros(m)

        for j in range(m):
            if tp[j] + fn[j]:
                tpr[j] = float(tp[j]) / float(tp[j] + fn[j])
            else:
                tpr[j] = 1
            if fp[j] + tn[j]:
                tnr[j] = float(tn[j]) / float(fp[j] + tn[j])
            else:
                tnr[j] = 1
            if tp[j] + fp[j]:
                ppv[j] = float(tp[j]) / float(tp[j] + fp[j])
            else:
                ppv[j] = 1
            if fn[j] + tn[j]:
                npv[j] = float(tn[j]) / float(fn[j] + tn[j])
            else:
                npv[j] = 1

        # Compute AUROC as the area under a piecewise linear function with TPR /
        # sensitivity (x-axis) and TNR / specificity (y-axis) and AUPRC as the area
        # under a piecewise constant with TPR / recall (x-axis) and PPV / precision
        # (y-axis).

        for j in range(m - 1):
            auroc_l[k] += 0.5 * (tpr[j + 1] - tpr[j]) * (tnr[j + 1] + tnr[j])
            auprc_l[k] += (tpr[j + 1] - tpr[j]) * ppv[j + 1]

    for i in range(num_classes):
        auroc += auroc_l[i] * C_l[i]
        auprc += auprc_l[i] * C_l[i]

    auroc = float(auroc) / float(num_classes)
    auprc = float(auprc) / float(num_classes)

    return auroc, auprc


def save_checkpoint(
    save_file_path, epoch, model, optimizer, scheduler, save_submodels=True
):
    if hasattr(model, "module"):
        model_state_dict = model.module.state_dict()
    else:
        model_state_dict = model.state_dict()
    if not save_submodels:
        model_state_dict = {
            k: v for k, v in model_state_dict.items() if not k.startswith("sub_model")
        }
    save_states = {
        "epoch": epoch,
        # 'arch': arch,
        "state_dict": model_state_dict,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    }
    torch.save(save_states, save_file_path)


class SaveBestModel:
    """
    Class to save the best model while training. If the current epoch's
    validation metric is better than the previous least less, then save the
    model state.
    """

    def __init__(self, metric, save_path, phase, save_max=True, save_submodels=True):
        self.metric = metric
        self.save_max = save_max
        self.save_submodels = save_submodels
        self.best = float(0) if save_max else float("inf")
        self.best_epoch = 0
        self.save_path = save_path
        self.phase = phase
        self.save_fname = self.fname()

    def __call__(self, current, epoch, model, optimizer, scheduler):
        if ((current > self.best) and self.save_max) or (
            (current < self.best) and not self.save_max
        ):
            if os.path.isfile(self.save_path / self.save_fname):
                os.remove(self.save_path / self.save_fname)

            self.best = current
            self.best_epoch = epoch
            print("Best {} {}: {}".format(self.phase, self.metric, self.best))
            print("Saving best model for epoch: {}".format(epoch))
            self.save_fname = self.fname()
            save_checkpoint(
                self.save_path / self.save_fname,
                epoch,
                model,
                optimizer,
                scheduler,
                self.save_submodels,
            )

    def fname(self):
        save_fname = "{}_best_{}_{}_epoch{}.pth".format(
            self.phase, self.metric, self.best, self.best_epoch
        )
        return save_fname


def get_layer_input(activation, name):
    def hook(module, input, output):
        activation[name] = [i.detach() for i in input]

    return hook


def get_layer_output(activation, name):
    def hook(module, input, output):
        activation[name] = output.detach()

    return hook


class EarlyStopping:
    def __init__(self, patience, save_max=False):
        self.patience = patience
        self.save_max = save_max
        self.best = float(0) if save_max else float("inf")
        self.counter = 0
        self.stop = False

    def __call__(self, current):
        if ((current > self.best) and self.save_max) or (
            (current < self.best) and not self.save_max
        ):
            self.counter = 0
            self.best = current
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
