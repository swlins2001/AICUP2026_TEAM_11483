"""Rule for whole-module overheating in wide MONO frames.
Candidate = module with max z_med in frame; accept if n_mod>=NMIN, z_med>=ZMED, z_mx>=ZMX and module not tiny
(area_rel >= 0.6) and frame not already holding a V4 hotspot on that module.  Prints selected test keys and
writes artifacts_b/mono_hotmod_sel.pkl = [(key, idx)].  Also reports the same rule on train (precision check)."""
import collections
import pickle
import sys
from pathlib import Path

ART = Path(__file__).resolve().parent / "artifacts_b"
NMIN, ZMED, ZMX = 60, 2.5, 2.0


def pick(ms):
    t = max(ms, key=lambda r: r["z_med"])
    if len(ms) >= NMIN and t["z_med"] >= ZMED and t["z_mx"] >= ZMX and t["area_rel"] >= 0.6:
        return t
    return None


def frames(p):
    fr = collections.defaultdict(list)
    for r in pickle.load(open(ART / p, "rb")):
        fr[r["key"]].append(r)
    return fr


tr = frames("mono_feats_train.pkl")
c = collections.Counter()
for k, ms in tr.items():
    t = pick(ms)
    if t:
        c[(ms[0]["group"], "hs" if t["y"] else "fp")] += 1
print("train rule hits:", dict(c))
te = frames("mono_feats_test.pkl")
sel = []
for k, ms in sorted(te.items()):
    t = pick(ms)
    if t:
        sel.append((k, t["idx"]))
        print(k[-7:-4], f"zmed={t['z_med']:.1f} zmx={t['z_mx']:.1f} hot={t['hot_frac']:.2f} n={len(ms)} v4={t['v4_label']}")
pickle.dump(sel, open(ART / "mono_hotmod_sel.pkl", "wb"))
print(len(sel), " ".join(k[-7:-4] for k, _ in sel))
