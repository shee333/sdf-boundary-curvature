#!/usr/bin/env python3
"""下载 QUBIQ 2021 前列腺训练子集（55 例，每例 6 位标注者）。

数据托管在 LRZ，压缩包 1.5 GB；前列腺成员分散在其中。这里用 HTTP range
逐成员读取，只取 prostate/ 下的文件（约 43 MB 压缩）。已存在的文件跳过，
可重复运行。凭据：公开链接，无需登录。

输出：Data/QUBIQ/prostate/Training/caseXX/{image.nii.gz, task0*_seg0*.nii.gz}
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from remotezip import RemoteZip

URL = ("https://syncandshare.lrz.de/dl/fi7wpcsxhK9AjyjBU7vj5y8m/"
       "training_data_v3_QC.zip")
ROOT = Path(__file__).resolve().parents[1].parent / "Data" / "QUBIQ"


def members():
    with RemoteZip(URL) as z:
        return [n for n in z.namelist()
                if n.startswith("training_data_v3_QC/prostate/")
                and not n.startswith("__MACOSX") and not n.endswith("/")]


def fetch_one(name: str):
    out = ROOT / name.split("training_data_v3_QC/", 1)[1]
    if out.exists() and out.stat().st_size > 0:
        return name, "skip"
    out.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with RemoteZip(URL) as z, z.open(name) as f:
                data = f.read()
            tmp = out.with_suffix(out.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(out)
            return name, "ok"
        except Exception as e:  # noqa: BLE001
            if attempt == 2:
                return name, f"fail:{e}"
            time.sleep(1 + attempt)
    return name, "fail"


def main(n_threads: int = 8):
    names = members()
    print(f"members {len(names)}", flush=True)
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        for name, status in ex.map(fetch_one, names):
            done += 1
            if done % 50 == 0:
                print(f"[{done}/{len(names)}] {time.time()-t0:.0f}s {status}", flush=True)
    ok = sum(1 for p in (ROOT / "prostate").rglob("*.nii.gz") if p.stat().st_size > 0)
    print(f"done {ok} nii.gz files, {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
