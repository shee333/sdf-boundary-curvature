#!/usr/bin/env python3
"""从 ACDC 官方 Human Heart Project（Girder）匿名下载训练集。

主分析只需 ED 帧与其标注，因此只取 Info.cfg、ED 帧、ED 帧标注，
不下载 4D 电影序列（体积是前者的 ~14 倍）。并行 8 连接。

数据许可：CC BY-NC-SA 4.0，仅非商业科研，须署名并同许可共享衍生物。
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://humanheart-project.creatis.insa-lyon.fr/database/api/v1"
ROOT = Path(__file__).resolve().parents[2] / "Data" / "ACDC"
TRAIN_FOLDER = "63721d7073e9f0047faa0525"


def get(url: str, retries: int = 5) -> bytes:
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                return r.read()
        except Exception:  # noqa: BLE001
            if k == retries - 1:
                raise
            time.sleep(2 + 2 * k)
    return b""


def download(url: str, dest: Path, retries: int = 6) -> int:
    if dest.exists() and dest.stat().st_size > 0:
        return dest.stat().st_size
    tmp = dest.with_name(dest.name + ".part")
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=180) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 18)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp, dest)
            return dest.stat().st_size
        except Exception:  # noqa: BLE001
            if tmp.exists():
                tmp.unlink()
            if k == retries - 1:
                raise
            time.sleep(3 + 3 * k)
    return 0


def fetch_patient(p: dict) -> dict:
    pdir = ROOT / "training" / p["name"]
    pdir.mkdir(parents=True, exist_ok=True)
    items = {i["name"]: i for i in json.loads(get(f"{BASE}/item?folderId={p['_id']}&limit=30"))}
    info_bytes = get(f"{BASE}/item/{items['Info.cfg']['_id']}/download")
    (pdir / "Info.cfg").write_bytes(info_bytes)
    text = info_bytes.decode("utf-8", "ignore")
    ed = re.search(r"ED:\s*(\d+)", text)
    ed = int(ed.group(1)) if ed else 1
    wanted = [f"{p['name']}_frame{ed:02d}.nii.gz", f"{p['name']}_frame{ed:02d}_gt.nii.gz"]
    rec = {"patient": p["name"], "ed_frame": ed, "files": {}}
    for w in wanted:
        if w not in items:
            rec["files"][w] = -1
            continue
        rec["files"][w] = download(f"{BASE}/item/{items[w]['_id']}/download", pdir / w)
    if "MANDATORY_CITATION.md" in items:
        (pdir / "MANDATORY_CITATION.md").write_bytes(
            get(f"{BASE}/item/{items['MANDATORY_CITATION.md']['_id']}/download")
        )
    return rec


def main():
    (ROOT / "training").mkdir(parents=True, exist_ok=True)
    pats = json.loads(get(f"{BASE}/folder?parentType=folder&parentId={TRAIN_FOLDER}&limit=200"))
    pats = sorted(pats, key=lambda f: f["name"])
    print(f"patients: {len(pats)}", flush=True)
    recs = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for k, r in enumerate(ex.map(fetch_patient, pats), 1):
            recs.append(r)
            if k % 10 == 0 or k == len(pats):
                print(f"[{k}/{len(pats)}] {r['patient']}", flush=True)
    (ROOT / "manifest_download.json").write_text(
        json.dumps(recs, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
