r"""V25 候選檔檢查：和底稿（v18a.json）比，列出 EO／裂痕是否相同、IR 熱斑的增刪（COLOR／MONO 分開）、
同一位置只改幾何的熱斑數、根因文字有沒有變，最後跑官方 make_submission --check。
執行：python -I v25_verify.py <candidate.json> [base.json，預設 v18a]
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "02_Claude程式" / "V19_自我一致性檢查"))
import v19_common as C  # noqa: E402
from shapely.geometry import Polygon  # noqa: E402

V18A = ROOT / "01_提交檔" / "V18候選" / "v18a.json"


def iou(a, b):
    pa, pb = Polygon(a).buffer(0), Polygon(b).buffer(0)
    i = pa.intersection(pb).area
    return i / max(pa.area + pb.area - i, 1e-9)


def main():
    cand = sys.argv[1]
    base = sys.argv[2] if len(sys.argv) > 2 else str(V18A)
    a = json.load(open(base, encoding="utf-8")); b = json.load(open(cand, encoding="utf-8"))
    F = C.load_frames(); is_col = dict(zip(F["keys"], F["is_color"]))
    assert set(a) == set(b)
    rep = {"EO_identical(incl. crack)": all(a[k] == b[k] for k in a if "/EO/" in k)}
    add = {"COLOR": 0, "MONO": 0}; rem = {"COLOR": 0, "MONO": 0}; moved = {"COLOR": 0, "MONO": 0}
    panel_moved = 0; reason_changed = 0; panel_unexplained = 0
    for k in a:
        if "/IR/" not in k:
            continue
        t = "COLOR" if is_col[k] else "MONO"
        ha = [o for o in a[k] if o["label"] == "hotspot"]; hb = [o for o in b[k] if o["label"] == "hotspot"]
        used = set()
        for o in hb:  # 每個新熱斑找底稿中最像的熱斑（IoU ≥ 0.5 視為同一模組）
            best, bj = 0.0, None
            for j, p in enumerate(ha):
                if j in used:
                    continue
                v = 1.0 if p["points"] == o["points"] else iou(p["points"], o["points"])
                if v > best:
                    best, bj = v, j
            if bj is not None and best >= 0.5:
                used.add(bj)
                if ha[bj]["points"] != o["points"]:
                    moved[t] += 1
                if ha[bj].get("reason") != o.get("reason"):
                    reason_changed += 1
            else:
                add[t] += 1
        rem[t] += len(ha) - len(used)
        pa = {json.dumps(o["points"]) for o in a[k] if o["label"] == "solar_panel"}
        pb = {json.dumps(o["points"]) for o in b[k] if o["label"] == "solar_panel"}
        n_add_k = len(hb) - len(used); n_rem_k = len(ha) - len(used)
        panel_unexplained += max(0, len(pb - pa) - n_rem_k) + max(0, len(pa - pb) - n_add_k)
    rep.update({"hotspot_added": add, "hotspot_removed": rem, "hotspot_geometry_only": moved,
                "hotspot_reason_changed(same module)": reason_changed,
                "hotspot_total": sum(1 for k in b for o in b[k] if o["label"] == "hotspot"),
                "crack_total": sum(1 for k in b for o in b[k] if o["label"] == "crack"),
                "IR_panel_changes_not_explained_by_swaps": panel_unexplained})
    ok, msg = C.gc.check_submission_official(cand)
    rep["official_check"] = bool(ok)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    if not ok:
        print(msg)


if __name__ == "__main__":
    main()
