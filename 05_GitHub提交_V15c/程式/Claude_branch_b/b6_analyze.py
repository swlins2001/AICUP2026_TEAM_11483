import collections
import pickle
from pathlib import Path

import numpy as np

ART = Path(__file__).resolve().parent / "artifacts_b"
rows = pickle.load(open(ART / "mono_feats_train.pkl", "rb"))
fr = collections.defaultdict(list)
for r in rows:
    fr[(r["group"], r["key"])].append(r)
by_g = collections.defaultdict(list)
for (g, k), ms in fr.items():
    top = max(ms, key=lambda r: r["z_mx"])
    by_g[g].append((top["z_mx"], top["y"], sum(m["y"] for m in ms), len(ms), max(ms, key=lambda r: r["z_med"])["y"]))
for g in sorted(by_g):
    a = np.array(by_g[g], float)
    pos = a[:, 2] > 0
    print(g, "frames", len(a), "with_hs", int(pos.sum()), "nmod med", np.median(a[:, 3]),
          "| argmax z_mx is hs:", int(a[pos, 1].sum()), "/", int(pos.sum()),
          "argmax z_med is hs:", int(a[pos, 4].sum()),
          "| top z_mx (hs frames) q10/50:", np.round(np.percentile(a[pos, 0], [10, 50]), 1) if pos.any() else "-",
          "(no-hs frames) q50/90/max:", np.round(np.percentile(a[~pos, 0], [50, 90, 100]), 1) if (~pos).any() else "-")
# reasons per group
rc = collections.defaultdict(collections.Counter)
for r in rows:
    if r["y"]:
        rc[r["group"]][r["reason"][:14]] += 1
for g in rc:
    print(g, rc[g].most_common(4))
