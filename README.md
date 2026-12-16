# PBL3 · SCL-UNet 2D（单元 A · ConvLSTM）实验包

面向 GPU 机器的自包含实验包。数据缓存已随包附带，**无需下载 AMOS22 原始数据**即可全部跑通。

## 一、这个包回答什么问题

核心问题：**对层间上下文的循环建模（ConvLSTM），相比朴素的多切片拼接，能否减少
PBL1 中最典型的层间断裂与小器官漏分？收益是否值得参数量与训练/推理时间的代价？**

消融链（全部固定 seed=42、同一数据划分、同一评估代码，只有被消融的模块不同）：

| 实验 | mode | k | 说明 | 回答的问题 |
|---|---|---|---|---|
| A0（PBL1 已有） | — | 1 | 预训练 2D U-Net，不重跑 | CNN 基线（raw 83.69/71.57；+后处理 84.14/72.25） |
| A0b | single | 1 | 自研结构单切片从零训练 | 从零构建 vs 预训练（A0b vs A0）；自研基线 |
| A1 | concat | 3 | 多切片特征拼接，无循环 | 多切片信息本身的贡献（A1 vs A0b） |
| A2 | convlstm | 3 | **主模型**：ConvLSTM 循环 | 循环建模的净增益（A2 vs A1） |
| A3k5 | convlstm | 5 | 序列长度 5 | 长程依赖的收益边界（A3k5 vs A2） |

模型：SCL-Enc 编码器（stem 32 + 四阶段 32/64/128/256，GN+SiLU+残差）+ ConvLSTM(hidden=128)
+ 对称解码器，只输出中心切片 16 类掩码。参数量：A0b 2.11M / A1 2.30M / A2 3.91M。

## 二、环境要求

- Python ≥ 3.10，PyTorch ≥ 2.0（CUDA 版），numpy，pillow
- 安装示例：`pip install torch --index-url https://download.pytorch.org/whl/cu121`
- 显存：8GB 足够（默认 batch=8 + AMP）；不依赖任何预训练权重

## 三、怎么跑

```bash
cd pbl3_scl_unet_2d

# 0) 冒烟测试（约几分钟，验证环境 OK，损失会下降即正常）
python src/train_scl.py --exp A2 --epochs 1 --limit-train 64 --limit-val 2

# 1) 正式训练（按 A0b → A1 → A2 → A3k5 顺序，单任务运行，勿并行抢显存）
python src/train_scl.py --exp A0b
python src/train_scl.py --exp A1
python src/train_scl.py --exp A2
python src/train_scl.py --exp A3k5

# 2) 独立测试集评估（全部实验结束后，每个实验只跑一次）
python src/eval_scl.py --exp A0b --split test --inference-time
python src/eval_scl.py --exp A1  --split test --inference-time
python src/eval_scl.py --exp A2  --split test --inference-time
python src/eval_scl.py --exp A3k5 --split test --inference-time
```

中断了可用 `--resume` 续训（如 `python src/train_scl.py --exp A2 --resume`）。

每个实验在 `outputs/<实验名>/` 下自动产出：

- `config.json`：该组全部超参数
- `log.csv`：逐 epoch 训练损失 / 验证 mean15 / mean7 / 学习率 / 耗时
- `best.pt` + `best_val.json`：验证集最优权重与指标
- `last.pt`：断点续训用
- `train_time.json`：总训练时长
- `results_test.json`（跑完第 2 步后）：逐病例逐器官 Dice、mean15/mean7、每层推理时间

## 四、包内附带的真实运行产出（outputs_gpu/）

本包代码已在 NVIDIA RTX 4060 Laptop 8GB（CUDA 12.6 / torch 2.14.1+cu126）上按上述
流程完整跑通四组消融（各 80 epoch，seed=42），真实运行记录随包附在 `outputs_gpu/`：

- `A0b / A1 / A2 / A3k5`：config.json（全部超参数）、log.csv（逐 epoch 训练/验证记录）、
  best_val.json（验证集最优轮指标）、results_test.json（独立测试集逐病例逐器官 Dice 与
  每层推理时间）、train_time.json（总训练时长）
- `env_info.txt`：运行环境；`run_log_gpu.txt`：完整运行日志
- `fix_eval_note.txt`：A1 拼接变体实现缺陷的发现与修复说明（详见实验报告第 4 章）

模型权重（best.pt / last.pt）因体积原因不随包，如需完整复现可按第三节重新训练
（四组合计约 5 小时）。

## 五、纪律（影响结果有效性，务必遵守）

- **不要改** seed、数据划分、损失、评估代码——所有组必须同口径，对比才成立
- 只按验证集选轮（代码已内置）；测试集在全部训练结束后才评估，每个实验只跑一次
- 不加翻转/旋转增强、不额外加模块、不调大模型——如需改动请先沟通
- 所有组按 A0b → A1 → A2 → A3k5 顺序单任务跑，不并行

## 六、目录结构

```
pbl3_scl_unet_2d/
├── README.md                    本文件
├── data_cache/
│   ├── train.npz                48 例训练缓存（与 PBL1 完全同源）
│   ├── val.npz                  12 例验证缓存（与 PBL1 完全同源）
│   ├── test.npz                 12 例独立测试缓存（PBL3 新增，从未被任何模型用过）
│   └── split_cases.json         三集合病例名单
├── results_baseline/            PBL1 的 A0 基线结果（对照用）
│   ├── results_pre.json         预训练 U-Net 普通推理：mean7 80.57 / mean15 68.43（val12）
│   ├── results_pre_post.json    预训练 U-Net：TTA raw 83.69/71.57；TTA+后处理 84.14/72.25（val12）
│   └── percase_dice.json        A0 逐病例 Dice
├── outputs_gpu/                 四组真实运行产出（内容见第四节）
└── src/
    ├── amos_io.py               NIfTI 零依赖读取（PBL1 原样复用）
    ├── prep_data.py             缓存构建（需原始数据时才用，含划分逻辑）
    ├── scl_model.py             SCL-UNet 三个变体
    ├── dataset.py               序列数据集与增强
    ├── losses.py                加权 CE + 软 Dice + 逐病例 Dice 口径
    ├── train_scl.py             训练入口
    └── eval_scl.py              评估入口
```

与 A0 对比的两个注意点：
1. 口径：results_pre.json 是 A0 普通推理（与 PBL3 各组同口径，无 TTA/后处理）；
   83.69/71.57 含 TTA，84.14/72.25 是 TTA+后处理（PBL1 最终成绩）。
2. 病例集合：A0 数字评自 PBL1 的 12 例验证集（本包 val.npz），PBL3 各组的
   results_test.json 评自独立测试集 test.npz——病例不同，绝对值不可直接横比。
   同集合对照请用 val12：A0 普通推理 80.57/68.43 vs 各组 best_val.json。
