# -*- coding: utf-8 -*-
"""SCL-UNet（2D 版）模型定义 —— PBL3 单元 A，全部从零初始化，无预训练权重。

三个变体共用同一套编码器/解码器，只换瓶颈融合方式（对应消融链）：
  mode="single"    A0b：单切片，无序列模块（自研结构的从零基线）
  mode="concat"    A1 ：k 层特征通道拼接融合，无循环
  mode="convlstm"  A2/A3：ConvLSTM 沿层间序列循环（主模型）
编码器 SCL-Enc：stem 32 通道 + 四阶段 32/64/128/256，每阶段
  GroupNorm + SiLU + 3×3 卷积 ×2 + 残差，首个卷积步长 2 下采样。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def gn(c):
    return nn.GroupNorm(min(8, c), c)


class ResBlock(nn.Module):
    """GN + SiLU + 3×3 卷积 ×2 + 残差；stride=2 时在第一个卷积下采样。"""

    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.n1 = gn(cin)
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.n2 = gn(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.short = (nn.Conv2d(cin, cout, 1, stride, 0, bias=False)
                      if (cin != cout or stride != 1) else nn.Identity())

    def forward(self, x):
        y = self.c1(F.silu(self.n1(x)))
        y = self.c2(F.silu(self.n2(y)))
        return y + self.short(x)


class SCLEnc(nn.Module):
    """自研编码器：输入 (B,1,256,256) → [32@256, 32@128, 64@64, 128@32, 256@16]。"""

    def __init__(self, in_ch=1):
        super().__init__()
        self.stem = nn.Conv2d(in_ch, 32, 3, 1, 1, bias=False)
        self.s1 = ResBlock(32, 32, stride=2)
        self.s2 = ResBlock(32, 64, stride=2)
        self.s3 = ResBlock(64, 128, stride=2)
        self.s4 = ResBlock(128, 256, stride=2)

    def forward(self, x):
        f0 = self.stem(x)
        f1 = self.s1(f0)
        f2 = self.s2(f1)
        f3 = self.s3(f2)
        f4 = self.s4(f3)
        return [f0, f1, f2, f3, f4]


class Decoder(nn.Module):
    """对称解码器：256@16 → 32@256，跳跃连接接编码器各阶段中心切片特征。"""

    def __init__(self, n_classes=16):
        super().__init__()
        self.d3 = ResBlock(256 + 128, 128)
        self.d2 = ResBlock(128 + 64, 64)
        self.d1 = ResBlock(64 + 32, 32)
        self.d0 = ResBlock(32 + 32, 32)
        self.head = nn.Sequential(gn(32), nn.SiLU(),
                                  nn.Conv2d(32, 32, 3, 1, 1, bias=False),
                                  nn.Conv2d(32, n_classes, 1))

    def forward(self, b, feats):
        """b: (B,256,16,16) 融合后的瓶颈特征；feats: 编码器 5 级特征（中心切片）。"""
        f0, f1, f2, f3 = feats[0], feats[1], feats[2], feats[3]
        y = F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False)
        y = self.d3(torch.cat([y, f3], 1))
        y = F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False)
        y = self.d2(torch.cat([y, f2], 1))
        y = F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False)
        y = self.d1(torch.cat([y, f1], 1))
        y = F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False)
        y = self.d0(torch.cat([y, f0], 1))
        return self.head(y)


class ConvLSTMCell(nn.Module):
    """ConvLSTM 单元：门为 3×3 卷积，隐状态保持空间结构。"""

    def __init__(self, cin, hidden):
        super().__init__()
        self.conv = nn.Conv2d(cin + hidden, 4 * hidden, 3, 1, 1)
        self.hidden = hidden

    def forward(self, x, state):
        h, c = state
        z = self.conv(torch.cat([x, h], dim=1))
        i, f, o, g = torch.chunk(z, 4, dim=1)
        i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
        c = f * c + i * torch.tanh(g)
        h = o * torch.tanh(c)
        return h, c


class SCLUNet(nn.Module):
    """SCL-UNet 2D：序列模型，只输出中心切片的 16 类掩码。

    forward 输入 x: (B,k,1,256,256)，输出 (B,16,256,256)（中心切片 logits）。
    """

    def __init__(self, n_classes=16, mode="convlstm", hidden=128, k=3):
        super().__init__()
        assert mode in ("single", "concat", "convlstm")
        self.mode = mode
        self.enc = SCLEnc(1)
        if mode == "concat":
            # 融合层必须在 __init__ 注册，保证参数进入优化器（2026-12-03 修复）
            self.fuse = nn.Conv2d(256 * k, 256, 1)
        elif mode == "convlstm":
            self.cell = ConvLSTMCell(256, hidden)
            self.proj = nn.Conv2d(hidden, 256, 1)
        self.dec = Decoder(n_classes)

    def forward(self, x):
        B, k = x.shape[0], x.shape[1]
        flat = x.reshape(B * k, *x.shape[2:])
        feats = self.enc(flat)  # 5 级，每级 (B*k,C,H,W)
        ctr = k // 2

        seq_feats = []
        for f in feats:
            C, H, W = f.shape[1:]
            seq_feats.append(f.reshape(B, k, C, H, W))

        if self.mode == "single":
            b = seq_feats[4][:, ctr]
            skip = [s[:, ctr] for s in seq_feats[:4]]
        elif self.mode == "concat":
            b = torch.cat([seq_feats[4][:, t] for t in range(k)], dim=1)
            b = self.fuse(b)
            skip = [s[:, ctr] for s in seq_feats[:4]]
        else:  # convlstm
            z = seq_feats[4]
            h = z.new_zeros(B, self.cell.hidden, *z.shape[3:])
            c = z.new_zeros(B, self.cell.hidden, *z.shape[3:])
            for t in range(k):
                h, c = self.cell(z[:, t], (h, c))
            b = self.proj(h)
            skip = [s[:, ctr] for s in seq_feats[:4]]
        return self.dec(b, skip)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
