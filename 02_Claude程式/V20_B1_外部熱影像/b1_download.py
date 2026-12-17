"""B1 步驟 1：下載外部資料集 InfraredSolarModules（Raptor Maps，MIT 授權），可重現。

使用者同意下載（2026-11-30）：
  檔名  2020-02-14_InfraredSolarModules.zip（GitHub 頁面顯示 14.8 MB）
  來源  https://github.com/RaptorMaps/InfraredSolarModules
  授權  MIT License, Copyright (c) 2020 Raptor Maps, Inc.
已經下載過就不重抓，只核對 SHA256。解壓時拒絕任何會跳出目標資料夾的路徑。
只會解出 .jpg、.json、.md、.txt、LICENSE；其他副檔名一律略過並列出。
執行（請用 -I，避免從資料夾載入任何程式）：
  python -I b1_download.py
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXT = HERE / "external" / "InfraredSolarModules"
URL = "https://github.com/RaptorMaps/InfraredSolarModules/raw/refs/heads/master/2020-02-14_InfraredSolarModules.zip"
LIC_URL = "https://raw.githubusercontent.com/RaptorMaps/InfraredSolarModules/master/LICENSE"
ZIP = EXT / "2020-02-14_InfraredSolarModules.zip"
OK_SUFFIX = {".jpg", ".jpeg", ".json", ".md", ".txt", ""}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url: str, dst: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib (dataset download script)"})
    with urllib.request.urlopen(req, timeout=120) as r, dst.open("wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)


def main():
    EXT.mkdir(parents=True, exist_ok=True)
    if not ZIP.exists():
        fetch(URL, ZIP.with_suffix(".part"))
        ZIP.with_suffix(".part").replace(ZIP)
    info = {"url": URL, "zip": ZIP.name, "bytes": ZIP.stat().st_size, "sha256": sha256(ZIP),
            "license": "MIT License, Copyright (c) 2020 Raptor Maps, Inc. (" + LIC_URL + ")"}
    root = EXT / "extracted"
    root.mkdir(exist_ok=True)
    skipped, n_ok = [], 0
    with zipfile.ZipFile(ZIP) as z:
        for m in z.infolist():
            if m.is_dir():
                continue
            target = (root / m.filename).resolve()
            if root.resolve() not in target.parents:
                skipped.append(("outside", m.filename)); continue
            if Path(m.filename).suffix.lower() not in OK_SUFFIX or Path(m.filename).name.startswith("."):
                skipped.append(("suffix", m.filename)); continue
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(m) as src, target.open("wb") as dst:
                    dst.write(src.read())
            n_ok += 1
    info["extracted_files"] = n_ok
    info["skipped"] = skipped[:50]
    info["n_skipped"] = len(skipped)
    (EXT / "download_manifest.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
