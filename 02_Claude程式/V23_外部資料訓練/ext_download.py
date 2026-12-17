r"""V23：下載外部熱影像資料集（使用者 2026-11-30 同意：Mavic 3T、sUAS、PVF-10），可重現。

python -I ext_download.py <mavic3t|suas|pvf10>
每個資料集放在 external\<名稱>\（只放資料，不放程式）。核對 md5（有公布的話），記錄 SHA256。
安全解壓：拒絕跳出目標資料夾的路徑；只解影像與標註類副檔名，其餘（程式、執行檔等）略過並列出。
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXT = HERE / "external"
OK_SUFFIX = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".json", ".txt", ".xml", ".csv", ".yaml", ".yml", ".md", ""}
DATASETS = {
    "mavic3t": {"url": "https://zenodo.org/records/16420123/files/Thermal%20PV%20Panel%20Detection%20Dataset%20for%20UAV%20Inspection.zip?download=1",
                "file": "mavic3t.zip", "md5": "c7c8b85ed4dbe6d7422e45b1776d3fa7",
                "source": "https://zenodo.org/records/16420123 (DOI 10.5281/zenodo.16420123)", "license": "CC BY 4.0"},
    "suas": {"url": "https://zenodo.org/records/20860870/files/PV_Fault_Classification_Dataset.zip?download=1",
             "file": "suas.zip", "md5": "9f8a4dc88a5e1474cdd30697079286bf",
             "source": "https://zenodo.org/records/20860870 (DOI 10.5281/zenodo.20860870)", "license": "CC BY 4.0"},
    "pvf10": {"url": "https://github.com/wangbobby1026/PVF-Dataset/raw/master/PVF-10.zip",
              "gdrive_id": "1SQq0hETXi8I3Kdq9tDAEVyZgIsRCbOah",
              "file": "pvf10.zip", "md5": None,
              "source": "https://github.com/wangbobby1026/PVF-Dataset (Wang et al., Applied Energy 376 (2024) 124187)",
              "license": "non-commercial research only (see repo LICENSE.md); user decided to use it (2026-11-30)"},
}
UA = {"User-Agent": "python-urllib (dataset download script)"}


def digest(p: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url: str, dst: Path) -> None:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r, dst.open("wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)


def fetch_gdrive(fid: str, dst: Path) -> None:
    base = "https://drive.usercontent.google.com/download"
    url = f"{base}?id={fid}&export=download"
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
        head = r.read(1 << 16)
        ctype = r.headers.get("Content-Type", "")
        if "text/html" in ctype:  # 大檔確認頁：取出 confirm／uuid 參數再抓一次
            page = head.decode("utf-8", "replace")
            params = dict(re.findall(r'name="(id|export|confirm|uuid)" value="([^"]*)"', page))
            url = f"{base}?{urllib.parse.urlencode(params)}"
            fetch(url, dst)
            return
        with dst.open("wb") as f:
            f.write(head)
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)


def is_zip(p: Path) -> bool:
    return p.exists() and p.stat().st_size > 1000 and zipfile.is_zipfile(p)


def main():
    name = sys.argv[1]
    d = DATASETS[name]
    out = EXT / name
    out.mkdir(parents=True, exist_ok=True)
    z = out / d["file"]
    if not is_zip(z):
        try:
            fetch(d["url"], z)
        except Exception as e:  # noqa: BLE001
            print("primary download failed:", repr(e))
        if not is_zip(z) and d.get("gdrive_id"):
            print("primary is not a zip (GitHub LFS bandwidth?) -> Google Drive mirror")
            fetch_gdrive(d["gdrive_id"], z)
    assert is_zip(z), f"{z} is not a zip file"
    info = {"name": name, "source": d["source"], "license": d["license"], "bytes": z.stat().st_size,
            "md5": digest(z, "md5"), "sha256": digest(z, "sha256")}
    if d["md5"]:
        info["md5_ok"] = info["md5"] == d["md5"]
        assert info["md5_ok"], "md5 mismatch"
    root = (out / "extracted").resolve()
    root.mkdir(exist_ok=True)
    skipped, n_ok = [], 0
    with zipfile.ZipFile(z) as zz:
        for m in zz.infolist():
            if m.is_dir():
                continue
            t = (root / m.filename).resolve()
            if root not in t.parents:
                skipped.append(("outside", m.filename)); continue
            nm = Path(m.filename).name
            if Path(nm).suffix.lower() not in OK_SUFFIX or nm.startswith(".") or "__MACOSX" in m.filename:
                skipped.append(("suffix", m.filename)); continue
            if not t.exists():
                t.parent.mkdir(parents=True, exist_ok=True)
                with zz.open(m) as s, t.open("wb") as f:
                    f.write(s.read())
            n_ok += 1
    info["extracted_files"] = n_ok; info["n_skipped"] = len(skipped); info["skipped"] = skipped[:30]
    (out / "download_manifest.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
