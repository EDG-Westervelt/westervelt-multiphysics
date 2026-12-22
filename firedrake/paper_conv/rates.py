"""Rates of the convergence runs of conv2d.py.

    python rates.py q4344_k1_D1 q3233_k1_D1          # errors, rates between consecutive meshes, least-squares rate (all meshes)
    python rates.py q4344_k1_D1 --min-N 32     # least-squares rate over the meshes with N >= 32 only

It also prints the relative errors, i.e. the errors divided by the same norms of the exact solution at T = 0.1
(computed here by Gauss quadrature; the DG norm of the exact theta is its H^1 norm, since theta = 0 on the boundary).

Reads results/<tag>/N<N>.csv (one file per mesh, written by conv2d.py) and prints, for every tag, the errors,
the rates between consecutive meshes, and the least-squares slope of log(error) against log(h).
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

KEYS = ["eu", "eux", "ev", "et", "etdg", "eC", "eCx"]
ROOT = Path(__file__).resolve().parent / "results"


def load(tag):
    rows = [next(csv.DictReader(open(f))) for f in (ROOT / tag).glob("N*.csv")]
    return sorted(({k: float(v) for k, v in r.items()} for r in rows), key=lambda r: r["N"])


def exact_norms(T=0.1, n=40):
    """Norms of the manufactured solution of conv2d.py at time T, keyed like the errors."""
    g, w = np.polynomial.legendre.leggauss(n)
    g, w = 0.5 * (g + 1), 0.5 * w
    x, y = np.meshgrid(g, g, indexing="ij")
    W = np.outer(w, w)
    om = math.pi / math.sqrt(2)
    pi = math.pi
    Phi = np.sin(0.5 * pi * x + 0.5) * np.cos(0.5 * pi * (1 - y))
    gPhi = [0.5 * pi * np.cos(0.5 * pi * x + 0.5) * np.cos(0.5 * pi * (1 - y)), 0.5 * pi * np.sin(0.5 * pi * x + 0.5) * np.sin(0.5 * pi * (1 - y))]
    S = np.sin(2 * pi * x) * np.sin(2 * pi * y)
    gS = [2 * pi * np.cos(2 * pi * x) * np.sin(2 * pi * y), 2 * pi * np.sin(2 * pi * x) * np.cos(2 * pi * y)]
    G = 1 + 0.5 * np.sin(2 * pi * x) * np.cos(2 * pi * y)
    gG = [pi * np.cos(2 * pi * x) * np.cos(2 * pi * y), -pi * np.sin(2 * pi * x) * np.sin(2 * pi * y)]
    a, b, c, d = math.cos(om * T), -om * math.sin(om * T), 1 + 0.5 * math.sin(2 * pi * T), 1 + 0.5 * math.sin(3 * T)
    nrm = lambda *fs: math.sqrt(sum(float(np.sum(W * f ** 2)) for f in fs))
    return dict(eu=nrm(a * Phi), eux=nrm(*(a * f for f in gPhi)), ev=nrm(b * Phi), et=nrm(c * S),
                etdg=nrm(c * S, *(c * f for f in gS)), eC=nrm(d * G), eCx=nrm(*(d * f for f in gG)))


def ls_rate(rows, k):
    return float(np.polyfit(np.log([r["h"] for r in rows]), np.log([r[k] for r in rows]), 1)[0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--min-N", type=int, default=0, help="least-squares fit over N >= min-N")
    a = ap.parse_args()
    for tag in a.tags:
        rows = load(tag)
        print(f"== {tag}")
        print("   N " + "".join(f"{k:>11}" for k in KEYS) + "   seconds")
        for r in rows:
            print(f"{int(r['N']):4d} " + "".join(f"{r[k]:11.3e}" for k in KEYS) + f"  {r['seconds']:8.1f}")
        print("rates between consecutive meshes")
        for r0, r1 in zip(rows, rows[1:]):
            s = math.log(r1["N"] / r0["N"])
            print(f"{int(r0['N']):3d}-{int(r1['N']):<3d}" + "".join(f"{math.log(r0[k] / r1[k]) / s:11.2f}" for k in KEYS))
        nr = exact_norms()
        print("relative errors")
        for r in rows:
            print(f"{int(r['N']):4d} " + "".join(f"{r[k] / nr[k]:11.2e}" for k in KEYS))
        fit = [r for r in rows if r["N"] >= a.min_N]
        if len(fit) >= 2:
            print(f"least squares over N = {int(fit[0]['N'])}..{int(fit[-1]['N'])}")
            print("        " + "".join(f"{ls_rate(fit, k):11.2f}" for k in KEYS))
