"""真实 CMR 数据的读取、切片选择与几何核验。

主分析：ACDC 舒张末期（ED）短轴中段左室腔（标签 3）掩膜。
只读原始文件；不做重采样、不填补孔洞、不合并标签。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

from .grid import Grid

LV_LABEL = 3
RV_LABEL = 1
MYO_LABEL = 2


@dataclass
class CaseQC:
    case_key: str
    phase: str
    slice_index: int = -1
    n_slices_lv: int = 0
    spacing_mm: tuple[float, float] = (np.nan, np.nan)
    slice_thickness_mm: float = np.nan
    affine_ok: bool = False
    orthogonal: bool = True
    lv_area_mm2: float = np.nan
    n_components: int = 0
    holes: int = 0
    touches_border: bool = False
    notes: str = ""

    def to_dict(self):
        d = asdict(self)
        d["spacing_mm"] = [float(x) for x in self.spacing_mm]
        return d


def load_nifti(path: Path):
    import nibabel as nib

    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)
    return data, img.affine, img.header.get_zooms()


def inplane_spacing(affine: np.ndarray, zooms, slice_axis: int):
    """由仿射矩阵取面内两轴间距与正交性。

    返回 (h_row, h_col, h_slice, orthogonal, ok)，其中行/列指去掉切片轴后的
    数组轴顺序（先出现的轴为行，后出现的为列）。
    """
    A = np.asarray(affine)[:3, :3]
    norms = np.linalg.norm(A, axis=0)
    ok = np.all(np.isfinite(A)) and np.all(norms > 0)
    if not ok:
        return np.nan, np.nan, np.nan, False, False
    U = A / norms
    off = np.abs(U.T @ U - np.eye(3))
    orthogonal = bool(off[np.triu_indices(3, 1)].max() < 1e-3)
    axes = [a for a in range(3) if a != slice_axis]
    return float(zooms[axes[0]]), float(zooms[axes[1]]), float(zooms[slice_axis]), orthogonal, True


def choose_mid_slice(mask3d: np.ndarray, label: int = LV_LABEL):
    """左室非空的切片中取中位层；偶数个时取更靠基底的一层。

    基底→心尖的顺序按左室面积单调下降判定；若无法判定则假定索引递增为基底→心尖。
    """
    areas = np.array([(s == label).sum() for s in mask3d], float)
    idx = np.where(areas > 0)[0]
    if len(idx) == 0:
        raise ValueError("no slice contains the LV label")
    # 基底→心尖方向：面积从大到小
    if areas[idx[0]] < areas[idx[-1]]:
        idx = idx[::-1]
    k = (len(idx) - 1) // 2  # 偶数时取更靠近索引 0（基底）的一层
    return int(idx[k]), idx, areas


def load_acdc(patient_dir: Path, phase: str = "ED", label: int = LV_LABEL):
    """读取一个 ACDC 病例的指定时相与中段切片。

    返回 (image2d, mask2d, grid, qc)。
    """
    pdir = Path(patient_dir)
    name = pdir.name
    info = {}
    cfg = pdir / "Info.cfg"
    if cfg.exists():
        for line in cfg.read_text().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                info[k.strip()] = v.strip()
    frame = int(info.get(phase, 1))
    img_path = pdir / f"{name}_frame{frame:02d}.nii.gz"
    gt_path = pdir / f"{name}_frame{frame:02d}_gt.nii.gz"
    if not img_path.exists() or not gt_path.exists():
        raise FileNotFoundError(f"missing {img_path.name} or {gt_path.name}")

    data, affine, zooms = load_nifti(img_path)
    gt, _, zgt = load_nifti(gt_path)
    # 切片轴 = 层厚最大的轴（ACDC 为 (行, 列, 层)）
    slice_axis = int(np.argmax(zooms))
    if gt.shape[slice_axis] != data.shape[slice_axis]:
        raise ValueError(f"image/gt slice axis mismatch {data.shape} vs {gt.shape}")
    h_row, h_col, h_slice, orth, ok = inplane_spacing(affine, zooms, slice_axis)

    k, idx, areas = choose_mid_slice(np.moveaxis(gt, slice_axis, 0), label)
    m2 = np.take(gt, k, axis=slice_axis) == label
    i2 = np.take(data, k, axis=slice_axis)

    qc = CaseQC(
        case_key=f"{name}_{phase}",
        phase=phase,
        slice_index=k,
        n_slices_lv=int(len(idx)),
        spacing_mm=(h_row, h_col),
        slice_thickness_mm=h_slice,
        affine_ok=ok,
        orthogonal=orth,
        lv_area_mm2=float(m2.sum() * h_row * h_col),
    )
    from scipy import ndimage as ndi

    lab, nlab = ndi.label(m2)
    qc.n_components = int(nlab)
    # 孔洞：不与图像边界连通的背景连通域
    lb, nb = ndi.label(~m2)
    border_labels = set(lb[0]) | set(lb[-1]) | set(lb[:, 0]) | set(lb[:, -1])
    qc.holes = int(len([x for x in range(1, nb + 1) if x not in border_labels]))
    qc.touches_border = bool(m2[0].any() or m2[-1].any() or m2[:, 0].any() or m2[:, -1].any())
    if not orth:
        qc.notes += "non_orthogonal_affine;"
    if qc.n_components > 1:
        qc.notes += f"multi_component:{qc.n_components};"

    grid = Grid(m2.shape[0], m2.shape[1], (h_row, h_col), origin=(0.0, 0.0))
    return i2, m2, grid, qc


def inventory_acdc(root: Path):
    """盘点本地 ACDC 目录：可读病例、ED 帧、标签与间距。"""
    rows = []
    for p in sorted(Path(root).glob("patient*")):
        rec = {"patient": p.name}
        try:
            _, m, grid, qc = load_acdc(p, "ED")
            rec.update(qc.to_dict())
            rec["ok"] = True
        except Exception as e:  # noqa: BLE001
            rec["ok"] = False
            rec["error"] = f"{type(e).__name__}: {e}"
        rows.append(rec)
    return rows


def save_inventory(rows, path: Path):
    import pandas as pd

    pd.DataFrame(rows).to_csv(path, index=False)
    return path
