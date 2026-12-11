"""Majority-class baselines for the same final seeds and pools that were run (read from the *_final.jsonl files).
global   = predict the most frequent TRAINING label (pooled over clients) for every image of the global test set
local    = each client predicts its own most frequent training label; accuracy on its local test set, averaged over clients"""
import json, os, types
import numpy as np, torch
import real_run as rr

def seeds_in(path):
    out = []
    for l in open(path):
        s = json.loads(l)["seed"]
        if s not in out: out.append(s)
    return out

def run(dataset, nc, pools, prefix="sweep", alpha=0.2, K=10, img=64, primary_n=5, out=None):
    res = {}
    for pool in pools:
        f = f"{prefix}_p{pool}_{dataset}_label_final.jsonl"
        if not os.path.exists(f): print(f"[majority] {dataset} pool {pool}: no final file, skipped"); continue
        seeds = seeds_in(f); rows = []
        rr.setup(types.SimpleNamespace(dataset=dataset, scenario="label", pretrained=False, device="cpu", img=img, pool=pool, nc=nc, alpha=alpha))
        for s in seeds:
            fed = rr.make_federation("label", K, s)
            ytr = torch.cat([fed["tr"][k][1] for k in range(K)]); m = int(torch.bincount(ytr, minlength=nc).argmax())
            g = float((fed["gte"][1] == m).float().mean())
            loc = float(np.mean([(fed["te"][k][1] == int(torch.bincount(fed["tr"][k][1], minlength=nc).argmax())).float().mean().item() for k in range(K)]))
            rows.append(dict(seed=s, global_majority=g, local_majority=loc))
        res[pool] = rows
        for lab, sl in (("first %d" % primary_n, rows[:primary_n]), ("all %d" % len(rows), rows)):
            print(f"[majority] {dataset} pool {pool} ({lab} seeds {[r['seed'] for r in sl]}): global-majority acc {np.mean([r['global_majority'] for r in sl]):.3f} | per-client-majority local acc {np.mean([r['local_majority'] for r in sl]):.3f}", flush=True)
    if out:
        json.dump(res, open(out, "w"), indent=1)
    return res
