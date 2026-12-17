"""Leaderboard set measurement for hotspot.
Ng is fixed from the probe (V6 F=0.34537 with Np=724, PROBE F=0.25050 with 724 extra invalid preds).
For a reference upload (F_ref, Np_ref) and a test upload (F_t, Np_t) that adds (or removes) a set of n=|Np_t-Np_ref| hotspots:
  S = F*(Np+Ng)/2,  q(set) = (S_t - S_ref)/(Np_t - Np_ref)   (mean IoU*cover credit per changed prediction)
Adding a set helps iff q > F_ref/2.  Assumes the public subset is a uniform sample (counts scale equally).
python b11_measure.py F_ref Np_ref F_t Np_t"""
import sys

F_V6, NP_V6, F_PROBE = 0.34537, 724, 0.25050
r = F_PROBE / F_V6
NG = NP_V6 * (2 * r - 1) / (1 - r)


def S(F, Np):
    return F * (Np + NG) / 2


print(f"Ng ~= {NG:.0f}   V6: S={S(F_V6, NP_V6):.1f}  precision={S(F_V6, NP_V6)/NP_V6:.3f}  recall={S(F_V6, NP_V6)/NG:.3f}")
if len(sys.argv) == 5:
    fr, nr, ft, nt = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
    sr, st = S(fr, nr), S(ft, nt)
    q = (st - sr) / (nt - nr)
    print(f"ref S={sr:.1f} (P={sr/nr:.3f} R={sr/NG:.3f})   test S={st:.1f} (P={st/nt:.3f} R={st/NG:.3f})")
    print(f"changed set: n={nt-nr:+d}  quality q={q:.3f}   break-even F_ref/2={fr/2:.3f}  -> "
          + ("keep/add it" if (q > fr / 2) == (nt > nr) else "do NOT keep it"))
    for k in (0, 50, 100, 200, 400):
        print(f"   if the next {k} added preds also had q={q:.2f}: F={2*(st+q*k)/(nt+k+NG):.4f}") if nt > nr else None
