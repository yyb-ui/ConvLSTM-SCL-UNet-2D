# -*- coding: utf-8 -*-
"""损失与指标 —— 加权 CE + 软 Dice；逐病例体素 Dice（口径与 PBL1 eval_percase 一致）。

PBL1 口径：对每个病例的每类体素 Dice（并集为 0 时该病例不计此类），
器官均值 = 有该器官病例的平均；mean15 = 15 器官均值的平均；
mean7 = {脾1, 右肾2, 左肾3, 肝6, 胃7, 主动脉8, 胰腺10}。
"""
import numpy as np
import torch
import torch.nn.functional as F

N_CLASSES = 16
ORGAN_NAMES = {1: "脾脏", 2: "右肾", 3: "左肾", 4: "胆囊", 5: "食管", 6: "肝脏",
               7: "胃", 8: "主动脉", 9: "下腔静脉", 10: "胰腺", 11: "右肾上腺",
               12: "左肾上腺", 13: "十二指肠", 14: "膀胱", 15: "前列腺/子宫"}
MEAN7 = (1, 2, 3, 6, 7, 8, 10)


def class_weights(mask_all):
    """从训练集标签统计类别权重：w = sqrt(total/(16*count))，截断 [0.5,10]。"""
    counts = np.bincount(mask_all.ravel(), minlength=N_CLASSES).astype(np.float64)
    total = counts.sum()
    w = np.zeros(N_CLASSES, dtype=np.float32)
    for c in range(1, N_CLASSES):
        w[c] = np.sqrt(total / (N_CLASSES * max(counts[c], 1.0)))
    w = np.clip(w / max(w[1:].mean(), 1e-6), 0.5, 10.0)
    w[0] = 0.3  # 背景降权
    return torch.from_numpy(w)


def weighted_ce(logits, target, weight):
    return F.cross_entropy(logits, target, weight=weight.to(logits.device))


def soft_dice(logits, target, n_classes=N_CLASSES, eps=1.0):
    """整 batch 的逐类软 Dice，返回 (1 - mean dice)。"""
    prob = F.softmax(logits, dim=1)
    target_1h = F.one_hot(target, n_classes)
    target_1h = target_1h.permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (prob * target_1h).sum(dim=dims)
    card = prob.sum(dim=dims) + target_1h.sum(dim=dims)
    dice = (2 * inter + eps) / (card + eps)
    return 1.0 - dice[1:].mean()


def loss_fn(logits, target, weight):
    return weighted_ce(logits, target, weight) + soft_dice(logits, target)


@torch.no_grad()
def case_dice_table(pred, gt):
    """单个病例的逐类体素 Dice。pred/gt: (n,256,256) numpy。返回 {cls: dice or None}。"""
    d = {}
    for cls in range(1, N_CLASSES):
        pp, gg = pred == cls, gt == cls
        card = int(pp.sum() + gg.sum())
        if card == 0:
            d[cls] = None  # 与 PBL1 一致：该病例无此器官不计
        else:
            d[cls] = 2 * int((pp & gg).sum()) / card
    return d


def aggregate(table):
    """table: {case: {cls: dice|None}} → (per_organ, mean7, mean15)。"""
    per_organ = {}
    for cls in range(1, N_CLASSES):
        vals = [d[cls] for d in table.values() if d[cls] is not None]
        per_organ[cls] = float(np.mean(vals)) * 100 if vals else None
    mean15 = float(np.mean([v for v in per_organ.values() if v is not None]))
    mean7 = float(np.mean([per_organ[c] for c in MEAN7 if per_organ[c] is not None]))
    return per_organ, mean7, mean15
