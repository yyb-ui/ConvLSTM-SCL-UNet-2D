# -*- coding: utf-8 -*-
"""SCL-UNet 2D 评估脚本 —— 在验证集或测试集上输出逐病例逐器官 Dice。

用法：
  python eval_scl.py --exp A2 --split val      # 验证集（训练过程中反复用）
  python eval_scl.py --exp A2 --split test     # 独立测试集（全部实验结束后只跑一次）
  python eval_scl.py --exp A2 --split test --inference-time

输出：<outputs>/<exp>/results_<split>.json，含 per_organ、mean7、mean15、
逐病例表、单例推理时间。口径与 PBL1 eval_percase 完全一致（体素级、缺席不计）。
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from dataset import EvalDataset
from losses import ORGAN_NAMES, aggregate, case_dice_table
from scl_model import SCLUNet, count_params

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(HERE, "..", "data_cache")
DEFAULT_OUT = os.path.join(HERE, "..", "outputs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--data-root", default=DEFAULT_DATA)
    ap.add_argument("--out-root", default=DEFAULT_OUT)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--inference-time", action="store_true")
    ap.add_argument("--limit-cases", type=int, default=0,
                    help=">0 时只评估前 N 个病例（冒烟测试，正式评估勿用）")
    args = ap.parse_args()

    exp_dir = os.path.join(args.out_root, args.exp)
    cfg = json.load(open(os.path.join(exp_dir, "config.json"), encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SCLUNet(n_classes=16, mode=cfg["mode"], hidden=cfg["hidden"], k=cfg["k"]).to(device)
    sd = torch.load(os.path.join(exp_dir, "best.pt"), map_location="cpu")
    model.load_state_dict(sd)
    model.eval()
    print(f"[{args.exp}] mode={cfg['mode']} k={cfg['k']} "
          f"params={count_params(model)/1e6:.2f}M  split={args.split}", flush=True)

    ev = EvalDataset(os.path.join(args.data_root, f"{args.split}.npz"), k=cfg["k"])
    cases = ev.cases[:args.limit_cases] if args.limit_cases > 0 else ev.cases
    table, times = {}, {}
    with torch.no_grad():
        for ci, case in enumerate(cases):
            x, y = ev.case_array(case)
            t0 = time.time()
            preds = []
            for i in range(0, len(x), args.batch):
                out = model(x[i:i + args.batch].to(device))
                preds.append(out.argmax(1).cpu().numpy())
            pred = np.concatenate(preds)
            if args.inference_time:
                times[case] = (time.time() - t0) / len(x)  # 每层平均秒数
            table[str(case)] = case_dice_table(pred, y)
            print(f"  [{ci+1}/{len(cases)}] {case} slices={len(x)}", flush=True)

    per_organ, mean7, mean15 = aggregate(table)
    result = {
        "exp": args.exp, "split": args.split,
        "mode": cfg["mode"], "k": cfg["k"],
        "n_params": count_params(model),
        "per_organ": {ORGAN_NAMES[c]: v for c, v in per_organ.items()},
        "per_class15": {str(c): per_organ[c] for c in range(1, 16)},
        "mean7": mean7, "mean15": mean15,
        "per_case": table,
    }
    if times:
        result["sec_per_slice"] = times
        result["mean_sec_per_slice"] = float(np.mean(list(times.values())))
    out_path = os.path.join(exp_dir, f"results_{args.split}.json")
    json.dump(result, open(out_path, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps({ORGAN_NAMES[c]: (round(per_organ[c], 2) if per_organ[c] else None)
                      for c in range(1, 16)}, ensure_ascii=False))
    print(f"mean7={mean7:.2f}  mean15={mean15:.2f}  -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
