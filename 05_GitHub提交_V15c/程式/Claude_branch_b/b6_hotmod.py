"""Find 'whole-module overheated' modules: rank MONO test modules by hot_frac / z_med / z_p90."""
import collections
import pickle
from pathlib import Path

ART = Path(__file__).resolve().parent / "artifacts_b"
SEEN = {"021", "022", "223", "283", "301", "459", "469", "516", "572", "607"}
fr = collections.defaultdict(list)
for r in pickle.load(open(ART / "mono_feats_test.pkl", "rb")):
    fr[r["key"]].append(r)
best = []
for k, ms in fr.items():
    t = max(ms, key=lambda r: r["z_p90"])
    best.append((t["z_p90"], t["hot_frac"], t["z_med"], k[-7:-4], len(ms), any(m["v4_label"] == "hotspot" for m in ms),
                 t["v4_label"]))
best.sort(reverse=True)
for b in best[:60]:
    print(f"zp90={b[0]:7.1f} hot={b[1]:.2f} zmed={b[2]:6.1f} {b[3]} n={b[4]:3d} v4frame={b[5]} v4mod={b[6]} {'<== seen' if b[3] in SEEN else ''}")
tr = collections.defaultdict(list)
for r in pickle.load(open(ART / "mono_feats_train.pkl", "rb")):
    tr[r["key"]].append(r)
print("TRAIN top z_p90 module per frame: by group, (is hs) counts at thresholds")
agg = collections.defaultdict(lambda: collections.Counter())
for k, ms in tr.items():
    t = max(ms, key=lambda r: r["z_p90"])
    g = ms[0]["group"]
    for thr in (4, 6, 8, 12):
        if t["z_p90"] >= thr:
            agg[(g, thr)]["hs" if t["y"] else "fp"] += 1
for key in sorted(agg):
    print(key, dict(agg[key]))
