"""Fit per-set hotspot prediction quality from public-LB hotspot F1 of V1..V5.
F1 = 2*S/(Np+Ng), S = sum_set q_set*count_in_version.  Sets:
 a=V4 COLOR, b=COLOR in V1&V5 not V4, c=new COLOR only in V5(/V3), d=old COLOR not in V5, m=V4 MONO, n=old MONO."""
import numpy as np
from scipy.optimize import lsq_linear

# counts per version for sets [a, b, c, d, m, n]
C = {
    "V1": [201, 123, 0, 29, 71, 0],
    "V2": [81, 21, 0, 4, 61, 43],
    "V3": [125, 38, 13, 18, 83, 24],
    "V4": [243, 0, 0, 0, 156, 0],
    "V5": [243, 123, 729, 0, 156, 0],
}
F = {"V1": 0.30677, "V2": 0.13958, "V3": 0.2014, "V4": 0.2580, "V5": 0.3302}
names = ["a_V4col", "b_V1col", "c_newcol", "d_oldcol", "m_V4mono", "n_oldmono"]
print("Ng  resid  " + "  ".join(names))
for Ng in [400, 500, 600, 700, 800, 1000, 1200, 1500, 2000]:
    A = np.array([C[v] for v in C], float)
    b = np.array([F[v] * (sum(C[v]) + Ng) / 2 for v in C])
    r = lsq_linear(A, b, bounds=(0, 0.92))
    print(Ng, round(float(np.abs(A @ r.x - b).max()), 1), np.round(r.x, 3))
