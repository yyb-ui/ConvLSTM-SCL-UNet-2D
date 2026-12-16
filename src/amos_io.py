# -*- coding: utf-8 -*-
"""AMOS22 零依赖 NIfTI 读取。

关键经验（2026-09-22 实测）：AMOS22 的 .nii.gz 头文件 dim 声明 (x,y,z)，
但数据实际按 z-fastest 存储，必须 reshape 成 (nz, ny, nx) 才是正确几何。
CT 强度需加 scl_inter(-1024) 转 HU。
"""
import gzip
import struct

import numpy as np

_DT = {2: np.uint8, 4: np.int16, 512: np.uint16, 8: np.int32, 16: np.float32}


def read_nifti(path):
    """读取 .nii.gz，返回 (volume_float32_HU_or_raw, is_label_helpers)。

    图像: 返回 HU 值 (nz, ny, nx)；标签: 返回 uint8 (nz, ny, nx)，值 0-15。
    """
    raw = gzip.open(path, "rb").read()
    hdr = raw[:352]
    dim = struct.unpack("<8h", hdr[40:56])
    nx, ny, nz = dim[1], dim[2], dim[3]
    datatype = struct.unpack("<h", hdr[70:72])[0]
    vox_offset = int(struct.unpack("<f", hdr[108:112])[0])
    slope = struct.unpack("<f", hdr[112:116])[0]
    inter = struct.unpack("<f", hdr[116:120])[0]
    dt = _DT.get(datatype, np.int16)
    arr = np.frombuffer(raw, dtype=dt, offset=vox_offset)
    if arr.size != nx * ny * nz:
        raise ValueError(f"{path}: size {arr.size} != {nx}*{ny}*{nz}")
    vol = arr.reshape((nz, ny, nx)).astype(np.float32)
    if slope not in (0.0, 1.0):
        vol *= slope
    if inter != 0.0:
        vol += inter
    return vol


def read_image_hu(path):
    return read_nifti(path)


def read_label(path):
    raw = gzip.open(path, "rb").read()
    hdr = raw[:352]
    dim = struct.unpack("<8h", hdr[40:56])
    nx, ny, nz = dim[1], dim[2], dim[3]
    datatype = struct.unpack("<h", hdr[70:72])[0]
    vox_offset = int(struct.unpack("<f", hdr[108:112])[0])
    dt = _DT.get(datatype, np.int16)
    arr = np.frombuffer(raw, dtype=dt, offset=vox_offset)
    return arr.reshape((nz, ny, nx)).astype(np.uint8)


# AMOS22 官方 15 器官标签（dataset.json / 论文 Table 1 顺序）
ORGAN_NAMES = {
    1: "脾脏", 2: "右肾", 3: "左肾", 4: "胆囊", 5: "食管",
    6: "肝脏", 7: "胃", 8: "主动脉", 9: "下腔静脉", 10: "胰腺",
    11: "右肾上腺", 12: "左肾上腺", 13: "十二指肠", 14: "膀胱", 15: "前列腺/子宫",
}
