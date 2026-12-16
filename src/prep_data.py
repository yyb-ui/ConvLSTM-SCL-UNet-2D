# -*- coding: utf-8 -*-
"""数据缓存构建脚本（PBL3 包内副本）—— test.npz 构建 + 全量缓存可复现。

说明：
  包内 data_cache/ 已附带 train.npz / val.npz / test.npz，与本机 PBL1 完全同源，
  正常情况下同学【不需要】运行本脚本。

仅当需要重建/扩容缓存时使用（需要原始 AMOS22 数据）：
  python prep_data.py --test-only --amos-root <AMOS22解压目录>
  python prep_data.py --amos-root <AMOS22解压目录> --n-train 48 --n-val 12

划分复现逻辑（seed=42）：
  1) 验证集名单直接读包内 data_cache/val.npz 的病例（权威口径，与 PBL1 评估一致）
  2) 训练集名单直接读包内 data_cache/train.npz 的病例
  3) 独立测试集：从 imagesVa 中未被验证集占用的病例里，
     用 default_rng(42) 抽 12 例（PBL3 新增，PBL1 从未用过）
预处理与 PBL1 相同：HU 窗 [-160,240] → ROI 裁剪 → 256×256，
训练集每例均匀抽最多 48 张含器官切片，验证/测试集保留全部含器官切片。
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from amos_io import read_image_hu, read_label

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "..", "data_cache")
SIZE = 256
HU_LO, HU_HI = -160.0, 240.0
SEED = 42


def list_ct(folder):
    fs = sorted(f for f in os.listdir(folder)
                if f.endswith(".nii.gz") and not f.startswith("."))
    return [f for f in fs if int(f[5:9]) < 500]


def roi_bbox(lab, margin_ratio=0.15, min_margin=24):
    zs, ys, xs = np.where(lab > 0)
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    side = max(y1 - y0, x1 - x0)
    m = max(int(side * margin_ratio), min_margin)
    ny, nx = lab.shape[1:3]
    y0, y1 = max(0, y0 - m), min(ny, y1 + m + 1)
    x0, x1 = max(0, x0 - m), min(nx, x1 + m + 1)
    h, w = y1 - y0, x1 - x0
    if h > w:
        cx = (x0 + x1) // 2
        x0, x1 = max(0, cx - h // 2), min(nx, cx - h // 2 + h)
    elif w > h:
        cy = (y0 + y1) // 2
        y0, y1 = max(0, cy - w // 2), min(nx, cy - w // 2 + w)
    return y0, y1, x0, x1


def case_slices(img, lab):
    y0, y1, x0, x1 = roi_bbox(lab)
    keep = [z for z in range(lab.shape[0]) if lab[z].max() > 0]
    imgs, masks = [], []
    for z in keep:
        sl = np.clip((img[z] - HU_LO) / (HU_HI - HU_LO), 0, 1)
        im = Image.fromarray((sl[y0:y1, x0:x1] * 255).astype(np.uint8))
        mk = Image.fromarray(lab[z][y0:y1, x0:x1])
        imgs.append(np.asarray(im.resize((SIZE, SIZE), Image.BILINEAR)))
        masks.append(np.asarray(mk.resize((SIZE, SIZE), Image.NEAREST)))
    return np.stack(imgs), np.stack(masks)


def build(files, root_split, out_dir, name, cap, suffix=""):
    X, Y, names = [], [], []
    for i, f in enumerate(files):
        img = read_image_hu(os.path.join(root_split, f))
        lab = read_label(os.path.join(root_split.replace("images", "labels", 1), f))
        x, y = case_slices(img, lab)
        if cap and len(x) > cap:
            idx = np.unique(np.linspace(0, len(x) - 1, cap).astype(int))
            x, y = x[idx], y[idx]
        X.append(x); Y.append(y); names += [f] * len(x)
        print(f"  [{name} {i+1}/{len(files)}] {f} slices={len(x)}", flush=True)
    np.savez_compressed(os.path.join(out_dir, f"{name}{suffix}.npz"),
                        img=np.concatenate(X), mask=np.concatenate(Y),
                        case=np.array(names))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--amos-root", default=r"D:/lenovo/datasets/amos22/amos22",
                    help="AMOS22 解压目录（含 imagesTr/labelsTr/imagesVa/labelsVa）")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--test-only", action="store_true",
                    help="只构建 test.npz（沿用 seed 42 划分逻辑）")
    ap.add_argument("--n-train", type=int, default=48)
    ap.add_argument("--n-val", type=int, default=12)
    ap.add_argument("--n-test", type=int, default=12)
    ap.add_argument("--cap", type=int, default=48)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tr = list_ct(os.path.join(args.amos_root, "imagesTr"))
    va = list_ct(os.path.join(args.amos_root, "imagesVa"))
    cache = os.path.join(args.out, "val.npz")
    if os.path.exists(cache):
        val_names = sorted(set(np.load(cache)["case"].tolist()))
        print(f"val 名单读自 {cache}（权威口径）: {len(val_names)} 例")
    else:
        rng0 = np.random.default_rng(SEED)
        va_pick = sorted(rng0.choice(len(va), args.n_val, replace=False))
        val_names = [va[i] for i in va_pick]
    if os.path.exists(os.path.join(args.out, "train.npz")):
        tr_names = sorted(set(np.load(os.path.join(args.out, "train.npz"))["case"].tolist()))
    else:
        rng1 = np.random.default_rng(SEED)
        tr_pick = sorted(rng1.choice(len(tr), args.n_train, replace=False))
        tr_names = [tr[i] for i in tr_pick]

    rest = [f for f in va if f not in val_names]
    overlap_guard = set(val_names) & set(rest)
    assert not overlap_guard, f"val 名单泄漏: {overlap_guard}"
    rng = np.random.default_rng(SEED)
    test_pick = sorted(rng.choice(len(rest), args.n_test, replace=False))
    test_names = [rest[i] for i in test_pick]
    print("val:", val_names)
    print("train:", tr_names)
    print("test:", test_names)
    json_names = {"val": val_names, "train": tr_names, "test": test_names}
    import json
    json.dump(json_names, open(os.path.join(args.out, "split_cases.json"), "w"),
              ensure_ascii=False, indent=1)

    if not args.test_only:
        build(tr_names, os.path.join(args.amos_root, "imagesTr"), args.out,
              "train", args.cap)
        build(val_names, os.path.join(args.amos_root, "imagesVa"), args.out,
              "val", None)
    build(test_names, os.path.join(args.amos_root, "imagesVa"), args.out,
          "test", None)
    print("done.")


if __name__ == "__main__":
    main()
