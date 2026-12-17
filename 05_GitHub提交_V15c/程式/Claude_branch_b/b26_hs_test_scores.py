"""Score every IR module of a submission with the full-frame hotspot model (mean of the 4 b24 fold models).
COLOR frames are mapped to grey with the empirical palette first (b23). Writes artifacts_b/hs_test_scores.pkl:
{key: {"color": bool, "objs": [(label, points, mean, p90, max), ...]}}
python b26_hs_test_scores.py <submission.json>"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

from b17_seg_train import ART, read
from b23_palette import is_color, to_gray
from b24_hs_train import HNet, module_stats, predict4

ROOT = Path(__file__).resolve().parents[2]
TE = ROOT / "資料/test/9_30_test_set"


def main():
    sub = json.load(open(sys.argv[1], encoding="utf-8"))
    nets = []
    for f in range(4):
        n = HNet(pretrained=False).cuda()
        n.load_state_dict(torch.load(ART / f"hs_IR_fold{f}.pt", map_location="cuda", weights_only=True))
        nets.append(n.eval())
    out = {}
    keys = [k for k in sub if "/IR/" in k]
    for t, k in enumerate(keys):
        im = read(TE / k)
        col = is_color(im)
        x = to_gray(im) if col else im
        hp = np.mean([predict4(n, x)[3] for n in nets], axis=0)
        objs = []
        for o in sub[k]:
            mean, p90, mx = module_stats(hp, o["points"]) if len(o["points"]) >= 3 else (0.0, 0.0, 0.0)
            objs.append((o["label"], o["points"], mean, p90, mx))
        out[k] = {"color": col, "objs": objs}
        if t % 100 == 0:
            print(t, k, col, sum(o[0] == "hotspot" for o in objs), "v-hs;", sum(o[2] >= 0.5 for o in objs), "model>=0.5", flush=True)
    pickle.dump(out, open(ART / "hs_test_scores.pkl", "wb"))


if __name__ == "__main__":
    main()
