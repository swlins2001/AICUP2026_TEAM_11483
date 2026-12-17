r"""V30 只採用候選檔的「刪除」（使用者 2026-12-02「做這個檔」）。

依據（V28 README「公榜結果」一節）：v28 在公榜退步（S 少 3.61）。用 v23e 的公榜結果拆解後推論：
v28 加入的熱斑大多是誤報，刪除的 25 個大多也是誤報。所以只採用 v28 的全部刪除、不採用加入。
規則固定、整批套用：v28 刪掉的 25 個全部刪；不根據公榜或 v23e 從中逐個挑。

做法（以 v18a.json 為底，只改熱斑集合有變的 IR 影格）：
  - 底稿熱斑在候選檔找不到對應（IoU ≥ 0.5，同 v25_verify）→ 刪除：在原位置換成候選檔裡蓋住它的面板物件
    （候選檔新出現、IoU 最大且 ≥ 0.5 的 solar_panel），也就是和 v28 完全相同的「熱斑變回面板」結果。
  - 候選檔新加入的熱斑 → 不採用，保留底稿原本的物件（面板）。
  - 其他物件（面板、根因文字）全部沿用底稿。
執行：python -I v30_remove_only.py <base v18a.json> <cand v28.json> <out.json>
"""
import json
import sys
from pathlib import Path

from shapely.geometry import Polygon


def iou(a, b):
    pa, pb = Polygon(a).buffer(0), Polygon(b).buffer(0)
    i = pa.intersection(pb).area
    return i / max(pa.area + pb.area - i, 1e-9)


def main():
    base_p, cand_p, out_p = sys.argv[1:4]
    base = json.load(open(base_p, encoding="utf-8"))
    cand = json.load(open(cand_p, encoding="utf-8"))
    assert set(base) == set(cand)
    out, n_rem, n_add_ignored, frames = {}, 0, 0, 0
    for k in base:
        ha = [o for o in base[k] if o["label"] == "hotspot"]
        hb = [o for o in cand[k] if o["label"] == "hotspot"]
        if "/IR/" not in k or {json.dumps(o["points"]) for o in ha} == {json.dumps(o["points"]) for o in hb}:
            out[k] = base[k]
            continue
        matched_b = set()
        removed = []
        for i, p in enumerate(ha):
            best, bj = 0.0, None
            for j, o in enumerate(hb):
                if j in matched_b:
                    continue
                v = 1.0 if p["points"] == o["points"] else iou(p["points"], o["points"])
                if v > best:
                    best, bj = v, j
            if bj is not None and best >= 0.5:
                matched_b.add(bj)
            else:
                removed.append(p)
        n_add_ignored += len(hb) - len(matched_b)
        base_panels = {json.dumps(o["points"]) for o in base[k] if o["label"] == "solar_panel"}
        new_panels = [o for o in cand[k] if o["label"] == "solar_panel" and json.dumps(o["points"]) not in base_panels]
        repl = {}
        used = set()
        for p in removed:
            best, bj = 0.0, None
            for j, o in enumerate(new_panels):
                if j in used:
                    continue
                v = iou(p["points"], o["points"])
                if v > best:
                    best, bj = v, j
            assert bj is not None and best >= 0.5, f"no replacement panel for removed hotspot in {k}"
            used.add(bj)
            repl[id(p)] = new_panels[bj]
        out[k] = [dict(repl[id(o)]) if id(o) in repl else o for o in base[k]]
        n_rem += len(removed)
        frames += 1 if removed else 0
    Path(out_p).write_text(json.dumps(out, ensure_ascii=False, allow_nan=False), encoding="utf-8", newline="\n")
    print(json.dumps({"IR_frames_changed": frames, "hotspots_removed": n_rem, "candidate_additions_ignored": n_add_ignored}))


if __name__ == "__main__":
    main()
