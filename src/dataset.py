# -*- coding: utf-8 -*-
"""序列数据集与增强 —— SCL-UNet 2D 训练/评估数据管线。

缓存格式（与 PBL1 完全一致）：
  train.npz / val.npz / test.npz：img uint8 (N,256,256)，mask uint8 (N,256,256) 值 0-15，
  case (N,) 病例文件名。img 已做 HU 窗 [-160,240] → ROI 裁剪 → 256×256。

关键纪律：
  - 序列只在同一病例内取，越界用边缘切片补齐（clamp）；
  - 只监督中心切片；每个含器官切片都会作为某条序列的中心出现；
  - 增强参数整条序列共享（相邻层亮度/伽马必须一致，否则引入虚假层间差异）；
  - 不做翻转/旋转（保持解剖方向一致性）。
"""
import numpy as np
import torch
from torch.utils.data import Dataset

SMALL_ORGANS = (10, 11, 12, 13)  # 胰腺、双肾上腺、十二指肠


class SeqDataset(Dataset):
    def __init__(self, npz_path, k=3, training=True,
                 small_ratio=0.5, seed=42):
        """training=True 时用均衡采样器（小器官切片 50%）；评估时顺序遍历全部切片。"""
        d = np.load(npz_path, allow_pickle=False)
        self.img = d["img"]
        self.mask = d["mask"]
        self.case = d["case"]
        self.k = k
        self.training = training
        self.small_ratio = small_ratio if training else 0.0
        self.rng = np.random.default_rng(seed)

        # 按病例分组切片索引（保持原有顺序 = 自头向脚）
        self.case_slices = []
        for c in np.unique(self.case):
            self.case_slices.append(np.where(self.case == c)[0])
        self.all_idx = np.concatenate(self.case_slices)

        has_small = np.zeros(len(self.img), dtype=bool)
        for cls in SMALL_ORGANS:
            has_small |= (self.mask == cls).any(axis=(1, 2))
        self.has_small = has_small
        self.small_idx = self.all_idx[has_small[self.all_idx]]

    def __len__(self):
        return len(self.all_idx)

    def _seq_indices(self, i):
        """以全局切片索引 i 为中心的 k 层序列，同病例内 clamp 补齐。"""
        arr = None
        for sl in self.case_slices:
            lo, hi = sl[0], sl[-1]
            if lo <= i <= hi:
                pos = int(np.searchsorted(sl, i))
                half = self.k // 2
                lo_p, hi_p = pos - half, pos - half + self.k
                lo_c = np.clip(lo_p, 0, len(sl) - self.k)
                return sl[lo_c:lo_c + self.k]
        raise IndexError(f"slice {i} not found in any case")

    def _augment(self, imgs):
        """imgs: (k,256,256) float [0,1]；整条序列共享同一组增强参数。"""
        if not self.training:
            return imgs
        g = self.rng.uniform(0.8, 1.25)          # 伽马
        b = self.rng.uniform(-0.06, 0.06)        # 亮度偏移
        c = self.rng.uniform(0.9, 1.12)          # 对比度缩放
        sigma = self.rng.uniform(0.0, 0.02)      # 高斯噪声
        out = np.empty_like(imgs)
        noise = self.rng.normal(0, sigma, imgs.shape).astype(np.float32)
        for t in range(imgs.shape[0]):
            x = np.clip(imgs[t], 0, 1) ** g
            x = np.clip((x - 0.5) * c + 0.5 + b + noise[t], 0, 1)
            out[t] = x
        return out

    def __getitem__(self, i):
        if self.training and self.small_ratio > 0:
            if self.rng.random() < self.small_ratio and len(self.small_idx) > 0:
                gi = int(self.rng.choice(self.small_idx))
            else:
                gi = int(self.rng.choice(self.all_idx))
        else:
            gi = int(self.all_idx[i % len(self.all_idx)])

        idxs = self._seq_indices(gi)
        imgs = self.img[idxs].astype(np.float32) / 255.0
        imgs = self._augment(imgs)
        x = torch.from_numpy(imgs[:, None].copy())
        y = torch.from_numpy(self.mask[gi].astype(np.int64))
        return x, y


class EvalDataset(Dataset):
    """评估用：按病例逐切片生成中心序列（顺序、无增强）。"""

    def __init__(self, npz_path, k=3):
        d = np.load(npz_path, allow_pickle=False)
        self.img = d["img"]
        self.mask = d["mask"]
        self.case = d["case"]
        self.k = k
        self.cases = list(np.unique(self.case))
        self.case_slices = {c: np.where(self.case == c)[0] for c in self.cases}

    def case_array(self, case):
        """返回某病例的 (x_all, y_all)：x (n,k,1,256,256) 序列，y (n,) 中心标签。"""
        sl = self.case_slices[case]
        half = self.k // 2
        xs, ys = [], []
        for pos in range(len(sl)):
            lo = np.clip(pos - half, 0, len(sl) - self.k)
            idxs = sl[lo:lo + self.k]
            xs.append(self.img[idxs].astype(np.float32) / 255.0)
            ys.append(self.mask[sl[pos]])
        x = torch.from_numpy(np.stack(xs)[:, :, None].copy())
        y = np.stack(ys).astype(np.int64)
        return x, y
