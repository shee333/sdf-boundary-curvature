#!/usr/bin/env python3
"""下载 QUBIQ 2021 肾脏 CT 训练子集（20 例，每例 3 位标注者）。

压缩包 1.5 GB，肾脏成员分散其中；按 HTTP range 逐成员读取，只取
kidney/Training 下的 .nii.gz（约 9 MB）。已存在文件跳过，可重复运行。

输出：Data/QUBIQ/kidney/Training/caseXX/{image.nii.gz, task01_seg0*.nii.gz}
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from remotezip import RemoteZip

URL = ("https://syncandshare.lrz.de/dl/fi7wpcsxhK9AjyjBU7vj5y8m/"
       "training_data_v3_QC.zip")
ROOT = Path(__file__).resolve().parents[2] / "Data" / "QUBIQ" / "kidney"


def one(name: str):
    out = ROOT / name.split("training_data_v3_QC/kidney/", 1)[1]
    if out.exists() and out.stat().st_size > 0:
        return "skip"
    out.parent.mkdir(parents=True, exist_ok=True)
    with RemoteZip(URL) as z, z.open(name) as f:
        out.write_bytes(f.read())
    return "ok"


def main(n_threads: int = 8):
    with RemoteZip(URL) as z:
        names = [n for n in z.namelist()
                 if n.startswith("training_data_v3_QC/kidney/") and n.endswith(".nii.gz")]
    print(f"files {len(names)}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        list(ex.map(one, names))
    print(f"done {time.time()-t0:.0f}s -> {ROOT}")


if __name__ == "__main__":
    main()
