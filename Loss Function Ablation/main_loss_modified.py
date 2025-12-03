import os
import pprint
from dataloader import build_HDF5_feat_dataset
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, precision_recall_fscore_support
import torch
from torch.utils.data import DataLoader
import argparse
import yaml
from utils import Struct, MetricLogger, accuracy
from model import ABMIL
from torch import nn
import torch.nn.functional as F
import torchmetrics
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from model import ABMIL, ABMIL_Multihead, EntmaxAttentionMIL

import json
from collections import Counter

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def calculate_alpha_weights(dataset, num_classes, device):
    """
    Calculates class weights based on inverse class frequency.
    """
    print(f"Calculating class weights for {num_classes} classes...")

    # 1. Try to access labels directly (Standard for many MIL datasets like CLAM)
    if hasattr(dataset, 'labels'):
        all_labels = dataset.labels
    elif hasattr(dataset, 'slide_cls_ids'):
        # Common attribute name in some histopathology repos
        all_labels = dataset.slide_cls_ids
    else:
        # 2. Fallback: Iterate through the dataset (slower but works for any dataset)
        print("Note: Iterating dataset to extract labels (no .labels attribute found)...")
        all_labels = []
        for i in range(len(dataset)):
            # dataset[i] is expected to be a dict {'input': ..., 'label': ...}
            # We use .item() to get the integer from the tensor
            label = dataset[i]['label']
            if isinstance(label, torch.Tensor):
                label = label.item()
            all_labels.append(label)

    # 3. Calculate Counts
    counts = Counter(all_labels)
    print(f"Class counts: {counts}")

    # 4. Calculate Weights: Total / (Num_Classes * Count_i)
    # This formula keeps the weights centered around 1.0
    total_samples = len(all_labels)
    weights = []

    for i in range(num_classes):
        count = counts.get(i, 0)
        if count == 0:
            print(f"Warning: Class {i} has 0 samples in training set!")
            weight = 1.0
        else:
            weight = total_samples / (num_classes * count)
        weights.append(weight)

    # 5. Convert to Tensor and move to device
    alpha_tensor = torch.tensor(weights, dtype=torch.float32).to(device)
    print(f"Computed Alpha Weights: {alpha_tensor}")

    return alpha_tensor

class FocalLoss(nn.Module):
    """
    Multi-class focal loss.
    gamma: focusing parameter (typically 1–5, we’ll use 2.0 by default).
    alpha: optional class weighting vector (Tensor of shape [num_classes]).
    """
    def __init__(self, gamma: float = 2.0, alpha=None, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if alpha is not None:
            # alpha can be a list or tensor of shape [num_classes]
            self.register_buffer("alpha", torch.as_tensor(alpha, dtype=torch.float32))
        else:
            self.alpha = None

    def forward(self, logits, targets):
        """
        logits: [B, C]
        targets: [B] with class indices
        """
        # log_softmax for numerical stability
        log_probs = F.log_softmax(logits, dim=-1)          # [B, C]
        probs = log_probs.exp()                            # [B, C]

        targets = targets.long()
        b_idx = torch.arange(logits.size(0), device=logits.device)

        log_p_t = log_probs[b_idx, targets]                # [B]
        p_t = probs[b_idx, targets]                        # [B]

        # alpha_t: per-sample weighting
        if self.alpha is not None:
            alpha_t = self.alpha[targets]                  # [B]
        else:
            alpha_t = 1.0

        # focal term
        loss = -alpha_t * (1.0 - p_t) ** self.gamma * log_p_t  # [B]

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


# def train_one_epoch(model, criterion, data_loader, optimizer,
#                     device):
#     model.train()
#     for data in data_loader:
#         bag = data['input'].to(device, dtype=torch.float32)
#         batch_size = bag.shape[0]
#         label = data['label'].to(device)
#         train_logits = model(bag)
#         train_loss = criterion(train_logits.view(batch_size, -1), label)
#         optimizer.zero_grad()
#         train_loss.backward()
#         optimizer.step()

def train_one_epoch(model, criterion, data_loader, optimizer, device):
    model.train()
    metric_logger = MetricLogger(delimiter="  ")

    for data in data_loader:
        bag = data['input'].to(device, dtype=torch.float32)   # [B, N, D]
        batch_size = bag.shape[0]
        labels = data['label'].to(device)

        logits = model(bag)                                   # [B, C] effectively, with B=1 here
        loss = criterion(logits.view(batch_size, -1), labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # compute training accuracy
        with torch.no_grad():
            preds = torch.softmax(logits, dim=-1)
            acc1 = accuracy(preds, labels, topk=(1,))[0]

        metric_logger.update(loss=loss.item())
        metric_logger.meters['acc1'].update(acc1.item(), n=labels.shape[0])

    # Return epoch-level averages
    return metric_logger.loss.global_avg, metric_logger.acc1.global_avg


@torch.no_grad()
def evaluate(model, criterion, data_loader, device, conf):
    model.eval()
    y_pred = []
    y_true = []
    metric_logger = MetricLogger(delimiter="  ")
    for data in data_loader:
        image_patches = data['input'].to(device, dtype=torch.float32)
        labels = data['label'].to(device)
        slide_preds = model(image_patches)
        loss = criterion(slide_preds, labels)
        pred = torch.softmax(slide_preds, dim=-1)
        acc1 = accuracy(pred, labels, topk=(1,))[0]
        metric_logger.update(loss=loss.item())
        metric_logger.meters['acc1'].update(acc1.item(), n=labels.shape[0])
        y_pred.append(pred)
        y_true.append(labels)

    y_pred = torch.cat(y_pred, dim=0)
    y_true = torch.cat(y_true, dim=0)
    AUROC_metric = torchmetrics.AUROC(num_classes = conf.n_class, task='multiclass').to(device)
    AUROC_metric(y_pred, y_true)
    auroc = AUROC_metric.compute().item()
    F1_metric = torchmetrics.F1Score(num_classes=conf.n_class, average='macro').to(device)
    F1_metric(y_pred, y_true)
    f1_score = F1_metric.compute().item()
    print('* Acc@1 {top1.global_avg:.3f} loss {losses.global_avg:.3f} auroc {AUROC:.3f} f1_score {F1:.3f}'
          .format(top1=metric_logger.acc1, losses=metric_logger.loss, AUROC=auroc, F1=f1_score))

    return auroc, metric_logger.acc1.global_avg, f1_score, metric_logger.loss.global_avg


def main(args):
    
    with open(args.config, "r") as ymlfile:
        c = yaml.load(ymlfile, Loader=yaml.FullLoader)
        c.update(vars(args))
        print("Used config:", c, flush=True)
        conf = Struct(**c)
    
    train_data, val_data, test_data = build_HDF5_feat_dataset(conf.data_dir, conf=conf)

    train_loader = DataLoader(train_data, batch_size=conf.B, shuffle=True,
                              num_workers=conf.n_worker, pin_memory=conf.pin_memory, drop_last=True)
    val_loader = DataLoader(val_data, batch_size=conf.B, shuffle=False,
                             num_workers=conf.n_worker, pin_memory=conf.pin_memory, drop_last=False)
    test_loader = DataLoader(test_data, batch_size=conf.B, shuffle=False,
                             num_workers=conf.n_worker, pin_memory=conf.pin_memory, drop_last=False)
    
    # model = ABMIL(conf=conf, D=conf.D_feat)
    # # model = ABMIL_Multihead(conf=conf, D=conf.D_inner, num_heads=4)
    # # model = EntmaxAttentionMIL(conf=conf, D=conf.D_inner)

    model_type = getattr(conf, "model", "abmil")

    if model_type == "abmil":
        print("Using: ABMIL (single-head)")
        model = ABMIL(conf=conf, D=conf.D_feat)

    elif model_type == "multihead":
        print("Using: ABMIL Multi-Head Attention")
        model = ABMIL_Multihead(conf=conf, D=conf.D_inner, num_heads=4)

    elif model_type == "entmax":
        print("Using: Entmax Attention MIL")
        model = EntmaxAttentionMIL(conf=conf, D=conf.D_inner)

    else:
        raise ValueError(f"Unknown model type: {model_type}")

    model.to(device)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                  lr=conf.lr, 
                                  weight_decay=conf.wd)
    
    sched_warmup = LinearLR(
        optimizer,
        start_factor=0.01,  # ~0.0 to avoid zero-LR edge cases
        end_factor=1.0,
        total_iters=conf.warmup_epoch
    )

    # Cosine from base_lr -> eta_min
    sched_cosine = CosineAnnealingLR(
        optimizer,
        T_max=max(1, conf.train_epoch - conf.warmup_epoch),
        eta_min=1e-10
    )

    # Call warmup for first `warmup_epochs`, then cosine after
    scheduler = SequentialLR(
        optimizer,
        schedulers=[sched_warmup, sched_cosine],
        milestones=[conf.warmup_epoch]
    )

    # # Display the configuration settings
    # print('Configuration:')
    # pprint.pprint(conf)
    # criterion = nn.CrossEntropyLoss()

    print('Configuration:')
    pprint.pprint(conf)

    # Choose loss function
    if getattr(conf, "loss", "ce") == "ce":
        criterion = nn.CrossEntropyLoss()
        print("Using CrossEntropyLoss")
    else:
        # Calculate alpha weights dynamically from the training data
        alpha_weights = calculate_alpha_weights(train_data, conf.n_class, device)

        criterion = FocalLoss(
            gamma=getattr(conf, "focal_gamma", 2.0),
            alpha=alpha_weights
        )

        print(f"Using FocalLoss with gamma={getattr(conf, 'focal_gamma', 2.0)} and alpha={alpha_weights}")

    # best_state = {'epoch':-1, 'val_acc':0, 'val_auc':0, 'val_f1':0, 'test_acc':0, 'test_auc':0, 'test_f1':0}
    # for epoch in range(conf.train_epoch):
    #     train_one_epoch(model, criterion, train_loader, optimizer,
    #                     device)
    #
    #     val_auc, val_acc, val_f1, val_loss = evaluate(model, criterion, val_loader, device, conf)
    #     test_auc, test_acc, test_f1, test_loss = evaluate(model, criterion, test_loader, device, conf)
    #     scheduler.step()
    #     if val_f1 + val_auc > best_state['val_f1'] + best_state['val_auc']:
    #         best_state['epoch'] = epoch
    #         best_state['val_auc'] = val_auc
    #         best_state['val_acc'] = val_acc
    #         best_state['val_f1'] = val_f1
    #         best_state['test_auc'] = test_auc
    #         best_state['test_acc'] = test_acc
    #         best_state['test_f1'] = test_f1
    #
    # print("Results on best epoch:")
    # print(best_state)

    os.makedirs("logs_loss", exist_ok=True)

    best_state = {'epoch': -1, 'val_acc': 0, 'val_auc': 0, 'val_f1': 0,
                  'test_acc': 0, 'test_auc': 0, 'test_f1': 0}
    history = []

    for epoch in range(conf.train_epoch):
        train_loss, train_acc = train_one_epoch(model, criterion, train_loader, optimizer, device)

        val_auc, val_acc, val_f1, val_loss = evaluate(model, criterion, val_loader, device, conf)
        test_auc, test_acc, test_f1, test_loss = evaluate(model, criterion, test_loader, device, conf)

        scheduler.step()

        # Save best state (for the report)
        if val_f1 + val_auc > best_state['val_f1'] + best_state['val_auc']:
            best_state['epoch'] = epoch
            best_state['val_auc'] = val_auc
            best_state['val_acc'] = val_acc
            best_state['val_f1'] = val_f1
            best_state['test_auc'] = test_auc
            best_state['test_acc'] = test_acc
            best_state['test_f1'] = test_f1

        # Log this epoch’s metrics for plotting
        history.append({
            "epoch": epoch + 1,
            "train_loss": float(train_loss),
            "train_acc": float(train_acc),
            "val_loss": float(val_loss),
            "val_acc": float(val_acc),
            "val_auc": float(val_auc),
            "val_f1": float(val_f1),
            "test_loss": float(test_loss),
            "test_acc": float(test_acc),
            "test_auc": float(test_auc),
            "test_f1": float(test_f1),
        })

    # Save log file for this run
    log_name = f"{conf.dataset.lower()}_{conf.model}_{conf.loss}_gamma{getattr(conf, 'focal_gamma', 2.0)}.json"
    log_path = os.path.join("logs_loss", log_name)
    with open(log_path, "w") as f:
        json.dump(history, f, indent=2)

    print("Training history saved to:", log_path)
    print("Results on best epoch:")
    print(best_state)

# def get_arguments():
#     parser = argparse.ArgumentParser('Patch classification training', add_help=False)
#     parser.add_argument('--config', dest='config', default='config/camelyon_config.yml',
#                         help='settings of Tip-Adapter in yaml format')
#
#     args = parser.parse_args()
#     return args

def get_arguments():
    parser = argparse.ArgumentParser('Patch classification training', add_help=False)
    parser.add_argument('--config', dest='config', default='config/camelyon_config.yml',
                        help='settings of Tip-Adapter in yaml format')
    # Loss ablation options
    parser.add_argument('--loss', dest='loss', default='ce',
                        choices=['ce', 'focal'],
                        help='Which loss to use: ce (cross-entropy) or focal')
    parser.add_argument('--focal-gamma', dest='focal_gamma', type=float, default=2.0,
                        help='Gamma parameter for focal loss')

    parser.add_argument("--model",
        type=str,
        default="abmil",
        choices=["abmil", "multihead", "entmax"],
        help="Which MIL model to use: abmil, multihead, or entmax"
    )
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = get_arguments()
    main(args)