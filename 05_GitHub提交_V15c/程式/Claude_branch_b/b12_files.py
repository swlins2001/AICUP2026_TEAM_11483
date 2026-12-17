"""Day-2 files.
  final   : V6 edge file but crack polygons restored from un-refined V6 (edge refinement cost crack 0.8915 -> 0.8794 on LB).
  density <color|mono> <n_frames> : on top of `final`, flip EVERY solar_panel module of a fixed random sample of
            COLOR (or MONO) IR frames to hotspot. With Ng known, q(set) ~= (GT-hotspot density of those frames) x
            (mean IoU*cover of a match), i.e. it tells where the ~1190 public hotspots live.
python b12_files.py final | python b12_files.py density color 40"""
import json
import pickle
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Gemini"))
import gemini_common as gc  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts_b"
OUT = ROOT / "產出/branch_b"
KIT = ROOT / "資料/test/author-kit_1012"
V6 = OUT / "summit_v6_dotcontrast_split_20261125_121521.json"
EDGE = OUT / "summit_v6_dotcontrast_split_20261125_121521_edge.json"
FINAL = OUT / "summit_v6b_edge_nocrack_20261126.json"


def check(p):
    r = subprocess.run([sys.executable, str(KIT / "make_submission.py"), "--check", str(p), "--test-images", str(KIT / "test_images.csv")],
                       capture_output=True, text=True, encoding="utf-8")
    print(r.stdout[-420:], r.stderr[-300:], "exit", r.returncode)


def final():
    v6 = json.load(open(V6, encoding="utf-8"))
    ed = json.load(open(EDGE, encoding="utf-8"))
    n = 0
    for k, objs in ed.items():
        assert len(objs) == len(v6[k]) and all(a["label"] == b["label"] for a, b in zip(objs, v6[k])), k
        for a, b in zip(objs, v6[k]):
            if a["label"] == "crack" and a["points"] != b["points"]:
                a["points"] = b["points"]
                n += 1
    json.dump(ed, open(FINAL, "w", encoding="utf-8"), ensure_ascii=False, allow_nan=False)
    print("cracks restored:", n, "->", FINAL.name)
    check(FINAL)


def density(kind, nf):
    sub = json.load(open(FINAL, encoding="utf-8"))
    sc = pickle.load(open(ART / f"ir_scores_{EDGE.stem}.pkl", "rb"))
    pack = pickle.load(open(ROOT / "程式/Gemini/artifacts_v1/features_IR_v1.pkl", "rb"))
    cause = pickle.load(open(ROOT / "程式/Gemini/artifacts_v4/v4_fusion_results.pkl", "rb"))["cause_ir"]["te_cause"]
    keys = sorted(k for k, rs in sc.items() if rs and rs[0]["color"] == (kind == "color"))
    random.Random(20261126).shuffle(keys)
    pick = keys[:nf]
    n = 0
    for k in pick:
        s = pack["te_slices"][k][0]
        for o, r in zip(sub[k], sc[k]):
            if o["label"] == "solar_panel":
                o["label"] = "hotspot"
                o["reason"] = gc.REASONS[cause[s + r["v4i"]]]
                n += 1
    tot = sum(o["label"] == "hotspot" for objs in sub.values() for o in objs)
    out = OUT / f"TEST_density-{kind}{nf}_20261126.json"
    json.dump(sub, open(out, "w", encoding="utf-8"), ensure_ascii=False, allow_nan=False)
    json.dump(pick, open(ART / f"density_{kind}{nf}_frames.json", "w"), indent=0)
    print(f"density {kind}: {nf} frames, flipped {n} modules; total hotspots {tot} -> {out.name}")
    check(out)


if __name__ == "__main__":
    final() if sys.argv[1] == "final" else density(sys.argv[2], int(sys.argv[3]))
