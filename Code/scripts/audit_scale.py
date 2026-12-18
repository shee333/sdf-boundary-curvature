#!/usr/bin/env python3
"""物理尺度审计：记录影像头、读取库返回的间距与实际传给算法的 h。

第三轮指出，ACDC 的 pixdim 为 1.5625，而 sform 线性部分的列范数为 1；两者
不一致，必须确认管线用的是哪一个字段。本脚本对每例读取 ED 图像与标签，
打印/记录：
  - 数组形状、nibabel 版本
  - header.get_zooms()（来自 pixdim）
  - affine 列范数（来自 sform，若 sform_code>0）
  - 单位码（0 = 未指定）
  - 实际传给 Grid 的 (h_row, h_col) 与切片轴
并检查图像与标签的形状、affine 是否一致。

输出：Code/runs/scale_audit_<stamp>/{acdc.csv, kidney.csv, summary.txt}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdfgeo import io_cmr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ACDC = ROOT.parent / "Data" / "ACDC" / "training"
KID = ROOT.parent / "Data" / "QUBIQ" / "kidney" / "Training"
OUT = ROOT / "runs" / f"scale_audit_{time.strftime('%Y%m%d_%H%M%S')}"
UNIT = {0: "unknown", 1: "m", 2: "mm", 3: "um"}


def describe(path: Path):
    import nibabel as nib

    img = nib.load(str(path))
    h = img.header
    A = np.asarray(img.affine)[:3, :3]
    norms = np.linalg.norm(A, axis=0)
    q, s = int(h["qform_code"]), int(h["sform_code"])
    u = int(h.get_xyzt_units()[0] == "meter")  # 仅用于记录，下面直接读 codes
    codes = h["xyzt_units"]
    unit_code = int(codes) & 7
    return dict(shape="x".join(str(x) for x in img.shape),
                zooms=tuple(float(z) for z in (list(h.get_zooms()[:3]) + [1.0, 1.0])[:3]),
                pixdim=tuple(float(z) for z in h["pixdim"][1:4]),
                affine_norms=tuple(float(z) for z in norms),
                unit=UNIT.get(unit_code, f"code{unit_code}"),
                qform=q, sform=s, nib=float(nib.__version__.split(".")[0]) if False else nib.__version__)


def acdc_rows():
    rows = []
    for pdir in sorted(ACDC.glob("patient*")):
        name = pdir.name
        info = {}
        for line in (pdir / "Info.cfg").read_text().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                info[k.strip()] = v.strip()
        frame = int(info.get("ED", 1))
        ip = pdir / f"{name}_frame{frame:02d}.nii.gz"
        gp = pdir / f"{name}_frame{frame:02d}_gt.nii.gz"
        a, b = describe(ip), describe(gp)
        data, affine, zooms = io_cmr.load_nifti(ip)
        gt, gaff, gz = io_cmr.load_nifti(gp)
        ax = int(np.argmax(zooms))
        h_row, h_col, h_sl, orth, ok = io_cmr.inplane_spacing(affine, zooms, ax)
        rows.append(dict(
            case=name, image_shape=a["shape"], gt_shape=b["shape"],
            zooms=a["zooms"], affine_norms=a["affine_norms"], unit=a["unit"],
            qform=a["qform"], sform=a["sform"], slice_axis=ax,
            h_row=h_row, h_col=h_col, h_slice=h_sl, orthogonal=orth, affine_ok=ok,
            same_shape=(data.shape == gt.shape),
            same_affine=bool(np.allclose(affine, gaff)),
            gt_unit=b["unit"], gt_zooms=b["zooms"]))
    return rows


def kidney_rows():
    rows = []
    for cdir in sorted(KID.glob("case*")):
        ip = cdir / "image.nii.gz"
        if not ip.exists():
            continue
        a = describe(ip)
        segs = sorted(cdir.glob("task01_seg*.nii.gz"))
        b = describe(segs[0]) if segs else {}
        zooms = a["zooms"]
        ax = int(np.argmax(zooms))
        imp = np.asanyarray(__import__("nibabel").load(str(ip)).dataobj)
        h_row, h_col, h_sl, orth, ok = io_cmr.inplane_spacing(
            np.diag([zooms[0], zooms[1], zooms[2], 1.0]), zooms, ax)
        rows.append(dict(case=cdir.name, image_shape=a["shape"], n_seg=len(segs),
                         zooms=a["zooms"], affine_norms=a["affine_norms"],
                         unit=a["unit"], qform=a["qform"], sform=a["sform"],
                         slice_axis=ax, h_row=h_row, h_col=h_col, h_slice=h_sl,
                         seg_unit=b.get("unit"), seg_shape=b.get("shape")))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    a = pd.DataFrame(acdc_rows())
    k = pd.DataFrame(kidney_rows())
    a.to_csv(OUT / "acdc.csv", index=False)
    k.to_csv(OUT / "kidney.csv", index=False)
    lines = [
        f"ACDC cases {len(a)}",
        f"  unit codes: {a.unit.value_counts().to_dict()}",
        f"  h_row range {a.h_row.min():.4f}-{a.h_row.max():.4f}; h_col same: "
        f"{bool(np.allclose(a.h_row, a.h_col))}",
        f"  affine column norms: {sorted(set(round(x,3) for r in a.affine_norms for x in r))}",
        f"  image/gt same shape: {int(a.same_shape.sum())}/{len(a)}; same affine: {int(a.same_affine.sum())}/{len(a)}",
        f"  orthogonal: {int(a.orthogonal.sum())}/{len(a)}; affine_ok: {int(a.affine_ok.sum())}/{len(a)}",
        f"QUBIQ kidney cases {len(k)}",
        f"  unit codes: {k.unit.value_counts().to_dict()}",
        f"  zooms: {sorted(set(k.zooms.astype(str)))}",
        f"  affine column norms: {sorted(set(round(x,3) for r in k.affine_norms for x in r))}",
    ]
    txt = "\n".join(lines)
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "scale audit", "n_acdc": len(a), "n_kidney": len(k),
         "note": "h from header.get_zooms() (pixdim); affine used only for orthogonality"},
        indent=1), encoding="utf-8")
    print("->", OUT)


if __name__ == "__main__":
    main()
