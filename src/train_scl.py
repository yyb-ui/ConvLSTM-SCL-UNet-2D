# -*- coding: utf-8 -*-
"""SCL-UNet 2D 训练脚本 —— 一套代码跑全部消融组。

用法（示例）：
  python train_scl.py --exp A0b                 # 自研单切片从零基线
  python train_scl.py --exp A1                  # 多切片拼接（无循环）
  python train_scl.py --exp A2                  # ConvLSTM 主模型 (k=3)
  python train_scl.py --exp A3k5                # 序列长度 5
  python train_scl.py --exp A2 --epochs 2 --limit-train 20   # 冒烟测试

纪律：固定 seed=42；只按验证集 mean15 选最优轮；测试集不参与任何训练决策。
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from dataset import SeqDataset
from losses import aggregate, case_dice_table, class_weights, loss_fn
from scl_model import SCLUNet, count_params

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(HERE, "..", "data_cache")
DEFAULT_OUT = os.path.join(HERE, "..", "outputs")

EXPS = {
    "A0b":  ("single", 1),
    "A1":   ("concat", 3),
    "A2":   ("convlstm", 3),
    "A3k5": ("convlstm", 5),
    "A3k7": ("convlstm", 7),
}

SEED = 42


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def validate(model, loader_by_case, device, amp):
    """按病例滑窗推理整个验证集，返回 (mean15, per_organ, mean7, table)。"""
    model.eval()
    table = {}
    for case, (x, y) in loader_by_case.items():
        preds = []
        for i in range(0, len(x), 4):
            xb = x[i:i + 4].to(device, non_blocking=True)
            with torch.autocast("cuda", enabled=amp):
                out = model(xb)
            preds.append(out.argmax(1).cpu().numpy())
        pred = np.concatenate(preds)
        table[case] = case_dice_table(pred, y)
    per_organ, mean7, mean15 = aggregate(table)
    return mean15, per_organ, mean7, table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=sorted(EXPS))
    ap.add_argument("--data-root", default=DEFAULT_DATA)
    ap.add_argument("--out-root", default=DEFAULT_OUT)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--limit-train", type=int, default=0,
                    help=">0 时只用前 N 个训练样本（冒烟测试）")
    ap.add_argument("--limit-val", type=int, default=0,
                    help=">0 时每轮只验证前 N 个病例（冒烟测试，正式训练勿用）")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    mode, k = EXPS[args.exp]
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    out_dir = os.path.join(args.out_root, args.exp)
    os.makedirs(out_dir, exist_ok=True)

    print(f"[{args.exp}] mode={mode} k={k} device={device} amp={amp}", flush=True)

    train_ds = SeqDataset(os.path.join(args.data_root, "train.npz"), k=k,
                          training=True, seed=SEED)
    if args.limit_train > 0:
        idxs = list(range(min(args.limit_train, len(train_ds))))
        train_ds = torch.utils.data.Subset(train_ds, idxs)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
                          drop_last=True)
    # 权重统计（只用 train 拟合）
    d = np.load(os.path.join(args.data_root, "train.npz"))
    w = class_weights(d["mask"])

    from dataset import EvalDataset
    ev = EvalDataset(os.path.join(args.data_root, "val.npz"), k=k)
    val_cases = ev.cases[:args.limit_val] if args.limit_val > 0 else ev.cases
    val_by_case = {c: ev.case_array(c) for c in val_cases}
    print(f"train samples={len(train_ds)}  val cases={len(val_by_case)}", flush=True)

    model = SCLUNet(n_classes=16, mode=mode, hidden=args.hidden, k=k).to(device)
    n_params = count_params(model)
    print(f"params={n_params/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    steps_per_epoch = max(len(train_dl), 1)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup * steps_per_epoch

    def lr_at(step):
        if step < warmup_steps:
            return args.lr * (step + 1) / max(warmup_steps, 1)
        t = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 1e-5 + 0.5 * (args.lr - 1e-5) * (1 + np.cos(np.pi * t))

    scaler = torch.amp.GradScaler(enabled=amp)
    start_epoch, best15, global_step = 0, -1.0, 0

    last_path = os.path.join(out_dir, "last.pt")
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location="cpu")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch = ck["epoch"]
        best15 = ck["best15"]
        global_step = ck["global_step"]
        print(f"resume from epoch {start_epoch}", flush=True)

    cfg = {"exp": args.exp, "mode": mode, "k": k, "epochs": args.epochs,
           "batch": args.batch, "lr": args.lr, "weight_decay": args.weight_decay,
           "warmup": args.warmup, "hidden": args.hidden, "seed": SEED,
           "n_params": n_params, "n_train": len(train_ds),
           "device": str(device)}
    json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"),
              ensure_ascii=False, indent=1)

    log_path = os.path.join(out_dir, "log.csv")
    if start_epoch == 0:
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_mean15", "val_mean7",
                                    "lr", "epoch_sec"])

    t_train0 = time.time()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        ep_loss, ep_n, t0 = 0.0, 0, time.time()
        for x, y in train_dl:
            lr = lr_at(global_step)
            for g in opt.param_groups:
                g["lr"] = lr
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp):
                logits = model(x)
                loss = loss_fn(logits, y, w)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            ep_loss += float(loss) * len(x)
            ep_n += len(x)
            global_step += 1
        tr_loss = ep_loss / max(ep_n, 1)

        mean15, per_organ, mean7, _ = validate(model, val_by_case, device, amp)
        sec = time.time() - t0
        print(f"epoch {epoch+1}/{args.epochs}  loss={tr_loss:.4f}  "
              f"val mean15={mean15:.2f} mean7={mean7:.2f}  lr={lr:.2e}  {sec:.0f}s",
              flush=True)
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch + 1, f"{tr_loss:.4f}", f"{mean15:.3f}",
                                    f"{mean7:.3f}", f"{lr:.2e}", f"{sec:.1f}"])

        ck = {"model": model.state_dict(), "opt": opt.state_dict(),
              "scaler": scaler.state_dict(), "epoch": epoch + 1,
              "best15": best15, "global_step": global_step}
        torch.save(ck, last_path)
        if mean15 > best15:
            best15 = mean15
            torch.save(model.state_dict(), os.path.join(out_dir, "best.pt"))
            json.dump({"epoch": epoch + 1, "val_mean15": mean15,
                       "val_mean7": mean7, "per_organ": per_organ},
                      open(os.path.join(out_dir, "best_val.json"), "w"),
                      ensure_ascii=False, indent=1)
            print(f"  ** new best mean15={mean15:.2f}", flush=True)

    total_sec = time.time() - t_train0
    json.dump({"total_train_sec": total_sec, "best_val_mean15": best15},
              open(os.path.join(out_dir, "train_time.json"), "w"), indent=1)
    print(f"[{args.exp}] done. best val mean15={best15:.2f}, "
          f"train time={total_sec/3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
