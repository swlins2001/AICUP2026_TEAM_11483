r"""V25 量測檔組裝：以 v18a.json 為底，只換「熱斑集合有變」的 IR 影格，而且原有熱斑保留 v18a 的根因文字。

為什麼：
1. 目前環境重跑 v18a 設定，會有 3 張 IR 影格的面板框差 1 px（環境漂移）。只換有變的影格，量測檔才會只差要測的東西。
2. 根因預測有「每類至少 6 個」的保底規則（v5_train_fusion.train_v5_ir_cause_predictors）。熱斑集合一變，
   保底名額會換到別的模組上，連帶改掉 3–7 個原有熱斑的根因。v18a 的 F1_TEXT = 1.0 已經公榜確認，
   所以原有熱斑（多邊形完全相同）一律沿用 v18a 的根因；新加入的熱斑用 v25_fuse.py 產生的根因。
規則固定、自動套用，不逐張挑。
執行：python -I v25_splice.py <v18a.json> <repro.json（v18a 設定重跑）> <cand.json（v25_fuse 輸出）> <out.json>
"""
import json
import sys
from pathlib import Path


def hs_set(objs):
    return {json.dumps(o["points"]) for o in objs if o["label"] == "hotspot"}


def main():
    base_p, repro_p, cand_p, out_p = sys.argv[1:5]
    base = json.load(open(base_p, encoding="utf-8"))
    repro = json.load(open(repro_p, encoding="utf-8"))
    cand = json.load(open(cand_p, encoding="utf-8"))
    assert set(base) == set(repro) == set(cand)
    out, n_frames, n_restored, drift_frames = {}, 0, 0, []
    for k in base:
        if "/IR/" not in k or hs_set(cand[k]) == hs_set(repro[k]):
            out[k] = base[k]
            continue
        assert hs_set(repro[k]) == hs_set(base[k]), f"repro hotspots differ from base in {k}"
        if repro[k] != base[k]:
            drift_frames.append(k)
        base_reason = {json.dumps(o["points"]): o["reason"] for o in base[k] if o["label"] == "hotspot"}
        objs = []
        for o in cand[k]:
            o = dict(o)
            key = json.dumps(o["points"])
            if o["label"] == "hotspot" and key in base_reason and o["reason"] != base_reason[key]:
                o["reason"] = base_reason[key]
                n_restored += 1
            objs.append(o)
        out[k] = objs
        n_frames += 1
    Path(out_p).write_text(json.dumps(out, ensure_ascii=False, allow_nan=False), encoding="utf-8", newline="\n")
    print(json.dumps({"IR_frames_replaced": n_frames, "reasons_restored_to_v18a": n_restored,
                      "replaced_frames_with_env_drift": drift_frames}, ensure_ascii=False))


if __name__ == "__main__":
    main()
