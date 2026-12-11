"""Paired 95% t-intervals for LP-FT minus every other method, from the final-run jsonl files.
Usage:  python analysis/paired_stats.py RESULTS_DIR DATASET        e.g.  python analysis/paired_stats.py pla_results octmnist
Reads RESULTS_DIR/sweep_p{1000,2500,4700}_DATASET_label_final.jsonl. Prints, per pool, the first-5-seed (primary) and all-seed views,
plus the size-dependence statistic (Welch interval for gain@1000 - gain@4700, gain = LP-FT - local LP-FT control)."""
import json, sys, os, numpy as np
from scipy import stats

def load(d, ds, pool):
    R = {}
    for line in open(os.path.join(d, f"sweep_p{pool}_{ds}_label_final.jsonl")):
        if line.strip():
            r = json.loads(line); R.setdefault(r["name"], {})[r["seed"]] = r
    return R

def ci(x):
    x = np.asarray(x, float); n = len(x); m = x.mean(); h = stats.t.ppf(.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, m - h, m + h

if __name__ == "__main__":
    d, ds = sys.argv[1], sys.argv[2]; gains = {}
    for pool in (1000, 2500, 4700):
        R = load(d, ds, pool); seeds = sorted(R["lpft"]); print(f"\n{ds} pool {pool}: seeds {seeds}")
        for lab, sub in (("primary (first 5)", seeds[:5]), ("all seeds", seeds)):
            print(" ", lab, "mean local acc:", {m: round(float(np.mean([R[m][s]["acc"] for s in sub])), 3) for m in R})
            for o in R:
                if o == "lpft": continue
                m, lo, hi = ci([R["lpft"][s]["acc"] - R[o][s]["acc"] for s in sub]); print(f"    lpft - {o:11s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        gains[pool] = [R["lpft"][s]["acc"] - R["local_lpft"][s]["acc"] for s in seeds]
    for lab, k in (("primary", 5), ("all", None)):
        a, b = np.array(gains[1000][:k]), np.array(gains[4700][:k]); va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)); dlt = a.mean() - b.mean(); h = stats.t.ppf(.975, df) * np.sqrt(va + vb)
        print(f"\nsize dependence ({lab}): gain@1000 - gain@4700 = {dlt:+.3f} [{dlt - h:+.3f}, {dlt + h:+.3f}]")
