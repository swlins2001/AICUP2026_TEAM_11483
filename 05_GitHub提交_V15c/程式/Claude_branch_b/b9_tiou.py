"""Official-rule TIoU accumulator (kit README section 5) for one class.  add(gts, preds) per image; f1() at end."""
import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree
from shapely.ops import unary_union


def to_poly(pts):
    p = np.array(pts, float)
    if len(p) == 2:
        (a, b), (c, d) = p
        p = np.array([[a, b], [c, b], [c, d], [a, d]])
    q = Polygon(p)
    if not q.is_valid:
        q = q.buffer(0)
    return q


class TIoU:
    def __init__(self):
        self.r = 0.0
        self.s = 0.0
        self.ng = 0
        self.np = 0

    def add(self, gts, preds):
        G = [to_poly(g) for g in gts]
        Pp = [to_poly(p) for p in preds]
        self.ng += len(G)
        self.np += len(Pp)
        if not G or not Pp:
            return
        tree_p = STRtree(Pp)
        tree_g = STRtree(G)
        for g in G:
            best, bi = 0.0, None
            for i in tree_p.query(g):
                a = g.intersection(Pp[i]).area
                if a > best:
                    best, bi = a, i
            if bi is not None and best > 0:
                u = g.area + Pp[bi].area - best
                self.r += best / u * best / g.area
        sc = {}
        for pi, p in enumerate(Pp):
            if p.area <= 0:
                continue
            cand = tree_g.query(p)
            inter = [(p.intersection(G[j]).area, j) for j in cand]
            inter = [x for x in inter if x[0] > 0]
            if not inter:
                continue
            a, j = max(inter)
            iou = a / (p.area + G[j].area - a)
            others = [G[jj] for _, jj in inter if jj != j]
            o = 0.0
            if others:
                o = p.intersection(unary_union(others)).difference(G[j]).area / p.area
            s = iou * (1 - o)
            if s > sc.get(j, (-1, None))[0]:
                sc[j] = (s, pi)
        self.s += sum(v[0] for v in sc.values())

    def f1(self):
        R = self.r / max(self.ng, 1)
        P = self.s / max(self.np, 1)
        return 2 * R * P / max(R + P, 1e-9), R, P
