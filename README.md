# ConvLSTM-SCL-UNet-2D

**PBL3 单元 A · RNN 序列建模** —— AMOS22 腹部 CT 15 器官分割，全部从零构建（无预训练权重）。

自研 **SCL-UNet 2D**：编码器沿层间序列用 **ConvLSTM** 循环建模，解码器只输出中心切片掩码。核心回答：对层间上下文的循环建模，相比朴素的多切片拼接，能否减少 PBL1 中最典型的层间断裂与小器官漏分，收益是否值得参数量与时间的代价。

> 环境：RTX 4060 Laptop 8GB · CUDA 12.6 · torch 2.14.1+cu126 · seed=42 · 各组 80 epoch

---

## 一、主要结果（全部真实实验数据）

四组消融，固定 seed=42、同一数据划分、同一评估代码，只有被消融的模块不同。
指标为 Dice×100；**mean15** = 15 器官平均，**mean7** = {脾、双肾、肝、胃、主动脉、胰腺} 7 器官平均。
验证集 val12（12 例）选轮，独立测试集 test12（12 例）只在全部训练结束后评估一次。

| 实验 | mode | k | 参数量 | best_val mean15/mean7（val12，最优轮） | test mean15/mean7（test12） | 训练时长 | 单层推理 |
|---|---|---|---|---|---|---|---|
| A0b | single | 1 | 2.11M | 69.35 / 81.72（ep20） | 69.22 / 80.26 | 0.97 h | 0.005 s |
| A1 | concat | 3 | 2.30M | 71.95 / 82.96（ep16） | 71.47 / 81.78 ⚠ | 1.20 h | 0.006 s |
| **A2（主模型）** | convlstm | 3 | **3.91M** | **74.81 / 84.58（ep51）** | **73.09 / 82.28** | 1.23 h | 0.007 s |
| A3k5 | convlstm | 5 | 3.91M | 73.51 / 84.81（ep33） | 73.39 / 82.41 | 1.57 h | 0.010 s |

⚠ A1 说明：融合层曾注册在优化器之后（训练全程未更新），发现后已修复并验证旧权重兼容，但该组未重跑。上表 A1 数字是**缺陷版训练的下界**，只作方向性参考，详见实验报告第 4 章的实现事故声明。

### 小器官（PBL1 层间断裂的痛点，test12）

| 器官 | A0b 单切片 | A2 ConvLSTM(k=3) | A3k5 (k=5) |
|---|---|---|---|
| 胰腺 | 54.29 | 59.24（+4.95） | 56.70 |
| 右肾上腺 | 45.87 | 54.87（+9.00） | **62.54** |
| 左肾上腺 | 52.05 | 55.89（+3.84） | **63.82** |
| 十二指肠 | 45.20 | 49.52（+4.32） | **52.65** |

肾上腺类随 k=5 继续大涨（+8.5 ~ +11.8），符合"肾上腺是跨多层的长条形小器官、更长序列提供更多上下文"的假设。

### 逐病例稳定性（A2 vs A0b，test12）

12 例中 **11 例改善**，最大单例 +7.64；仅 amos_0040 下降 3.17，已在报告中如实标注。

### 与 PBL1 预训练基线的对照（注意口径）

PBL1 的 A0（预训练 2D U-Net，29.02M）评自 **val12**，与 PBL3 的 best_val（val12）同集合可对照：

| 模型 | 参数量 | mean15 | mean7 |
|---|---|---|---|
| A0 预训练 U-Net 普通推理 | 29.02M | 68.43 | 80.57 |
| A0 + TTA | 29.02M | 71.57 | 83.69 |
| A0 + TTA + 后处理（PBL1 最终成绩） | 29.02M | 72.25 | 84.14 |
| **A2 从零训练（本仓库主模型）** | **3.91M** | **74.81** | **84.58** |

**从零训练的 A2 以 1/7.4 的参数量（3.91M vs 29.02M）在 mean15 上超过预训练基线 +TTA+后处理 2.56 分。**
test12 与 val12 病例不同，绝对值不可跨集合横比，故对照一律用 val12。

---

## 二、文件结构说明

### 本仓库布局

```
ConvLSTM-SCL-UNet-2D/
├── README.md                        本文件（项目说明 + 真实结果）
├── PBL3_实验报告_SCL-UNet_草履虫.docx   完整实验报告（问题/方法/结果/深入分析/局限/复现）
├── PBL3汇报_SCL-UNet_草履虫.pptx       汇报 PPT（13 页，约 6-7 分钟）
├── src/                             全部代码（7 个文件，无第三方分割库依赖）
│   ├── amos_io.py                   AMOS22 NIfTI 零依赖读取（纯 gzip/struct）
│   ├── prep_data.py                 数据缓存构建 + 三集合划分逻辑（seed=42）
│   ├── scl_model.py                 SCL-UNet 三变体（single/concat/convlstm）
│   ├── dataset.py                   序列数据集与整序列共享增强
│   ├── losses.py                    加权 CE + 软 Dice + 逐病例体素 Dice 口径
│   ├── train_scl.py                 训练入口（--exp A0b/A1/A2/A3k5 一套代码跑全部消融）
│   └── eval_scl.py                  评估入口（--split val/test，逐病例逐器官 Dice）
├── data_cache/
│   └── split_cases.json             三集合病例名单（train 48 / val 12 / test 12）
├── results_baseline/                PBL1 的 A0 基线结果（对照用）
│   ├── results_pre.json             预训练 U-Net 普通推理（val12）
│   ├── results_pre_post.json        +TTA / +TTA+后处理（val12）
│   └── percase_dice.json            A0 逐病例 Dice
└── outputs_gpu/                     四组真实运行产出
    ├── env_info.txt                 运行环境（GPU/CUDA/torch 版本）
    ├── run_log_gpu.txt              完整训练日志
    ├── fix_eval_note.txt            A1 实现缺陷的发现与修复说明
    └── A0b · A1 · A2 · A3k5/
        ├── config.json              该组全部超参数
        ├── best_val.json            验证集最优轮指标
        ├── log.csv                  逐 epoch 训练/验证记录
        ├── results_test.json        独立测试集逐病例逐器官 Dice + 推理时间
        └── train_time.json          总训练时长
```

### 完整自包含实验包（Release v1.0）

仓库不含 130MB 的数据缓存（npz），**一键复现请下载 [Release v1.0](https://github.com/yyb-ui/ConvLSTM-SCL-UNet-2D/releases/tag/v1.0)**：

| 附件 | 内容 |
|---|---|
| 代码_说明文档.zip（128.7MB） | 上述全部 + **data_cache/ 全量 npz 数据缓存**（train/val/test），无需下载 AMOS22 原始数据即可跑通全部实验 |
| A0b_best.pt · A1_best.pt · A2_best.pt · A3k5_best.pt | 四组验证集最优轮模型权重 |

---

## 三、复现步骤

```bash
# 解压 代码_说明文档.zip 后
cd pbl3_scl_unet_2d

# 0) 冒烟测试（几分钟）
python src/train_scl.py --exp A2 --epochs 1 --limit-train 64 --limit-val 2

# 1) 正式训练（按 A0b → A1 → A2 → A3k5 顺序，单任务运行）
python src/train_scl.py --exp A2          # 其余同理

# 2) 独立测试集评估（全部训练结束后，每组只跑一次）
python src/eval_scl.py --exp A2 --split test --inference-time

# 或直接加载 Release 权重评估
python src/eval_scl.py --exp A2 --split test   # 把 A2_best.pt 放入 outputs/A2/best.pt
```

从零重建数据缓存（需要 AMOS22 原始数据）：`python src/prep_data.py --amos-root <解压目录>`，划分逻辑见 `prep_data.py` 文档字符串。

---

## 四、报告与汇报

- **[实验报告（docx）](PBL3_实验报告_SCL-UNet_草履虫.docx)**：研究问题、方法（含架构图）、结果、深入分析（H1-H3 + 实现事故声明）、局限、复现指南、组内分工
- **[汇报 PPT（pptx）](PBL3汇报_SCL-UNet_草履虫.pptx)**：13 页，约 6-7 分钟

本作业遵循的评价纪律：验证集选轮、测试集只评一次、全部消融同口径、失败与缺陷如实记录。
