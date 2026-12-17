"""Assign every MONO test IR frame to its nearest train site (group) via ResNet34 (ImageNet, offline weights)
global embeddings + cosine kNN.  Sanity check: leave-one-frame-out kNN accuracy on train groups.
Output artifacts_b/site_knn.pkl: {test_key: (group, sim, top5_groups)}"""
import collections
import csv
import pickle
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts_b"
TR = ROOT / "資料/Train/9_16_train_set/train/IR/image"
TE = ROOT / "資料/test/9_30_test_set/test/IR/image"
W = ROOT / "pretrained_weights/resnet34-b627a593.pth"


def load(p):
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), 1)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (320, 256)).astype(np.float32) / 255.0
    x = np.stack([g] * 3)
    x = (x - np.array([0.485, 0.456, 0.406])[:, None, None]) / np.array([0.229, 0.224, 0.225])[:, None, None]
    return x.astype(np.float32)


@torch.no_grad()
def embed(paths, net):
    out = []
    for i in range(0, len(paths), 64):
        x = torch.from_numpy(np.stack([load(p) for p in paths[i:i + 64]])).cuda()
        f = net(x)
        out.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
    return np.concatenate(out)


def main():
    net = torchvision.models.resnet34()
    net.load_state_dict(torch.load(W, map_location="cpu"))
    net.fc = torch.nn.Identity()
    net = net.cuda().eval()
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(ROOT / "資料/test/SolarDefectDataset_supplement/train_groups.csv", encoding="utf-8"))}
    tr_ids = sorted(grp)
    ftr = embed([TR / f"{i}.jpg" for i in tr_ids], net)
    gtr = np.array([grp[i] for i in tr_ids])
    S = ftr @ ftr.T
    np.fill_diagonal(S, -1)
    nn = S.argmax(1)
    print("train LOO 1-NN site accuracy:", (gtr[nn] == gtr).mean())
    color = set(pickle.load(open(ART / "color_scores.pkl", "rb"))["color"])
    te_keys = [f"test/IR/image/{p.name}" for p in sorted(TE.glob("*.jpg"))]
    te_keys = [k for k in te_keys if k not in color]
    fte = embed([ROOT / "資料/test/9_30_test_set" / k for k in te_keys], net)
    St = fte @ ftr.T
    res = {}
    for k, row in zip(te_keys, St):
        o = np.argsort(-row)[:5]
        res[k] = (gtr[o[0]], float(row[o[0]]), list(gtr[o]))
    pickle.dump(res, open(ART / "site_knn.pkl", "wb"))
    c = collections.Counter(v[0] for v in res.values())
    print("test MONO frames per nearest site:", sorted(c.items()))
    sims = np.array([v[1] for v in res.values()])
    print("test nn sim q10/50/90:", np.percentile(sims, [10, 50, 90]).round(3),
          "| train LOO nn sim q10/50:", np.percentile(S.max(1), [10, 50]).round(3))


if __name__ == "__main__":
    main()
