"""Real-data run: MedMNIST (PneumoniaMNIST / PathMNIST ...) + torchvision EfficientNet-B0, SAME protocol as the proxy benchmark.

  pip install medmnist torchvision          (data + ImageNet weights download on YOUR machine; not reachable from the build sandbox)
  python real_run.py tune  --dataset pneumoniamnist --scenario label  --pretrained
  python real_run.py final --dataset pneumoniamnist --scenario label  --pretrained
  (also --scenario mixed ; PathMNIST: --dataset pathmnist)

Protocol: client-local split 25% test / 10% val / 65% train from a Dirichlet-skew partition of MedMNIST's *train* split (official test split unused);
hyper-parameters chosen on VALIDATION with tune seeds (default 100,101), results on fresh final seeds (default 30..34); pairs vs LP-FT.
'mixed' adds SIMULATED site shifts (blur/gain/bias/noise per site) -- MedMNIST has no real multi-site structure.
Comparability: FedVCK (AAAI-25) scores ONE global model on the official test set (Dir 0.05/0.02, 10 clients, 100 or 10 rounds). We also report a held-out GLOBAL test set
(personalised models evaluated on it), but our pool/split and models differ, so numbers are NOT directly comparable to theirs; FedVCK also shares condensed synthetic data, we share only weights.
Metrics: client-mean accuracy and balanced accuracy (= mean of sensitivity & specificity for binary tasks).
Device: --device cuda moves model+data to GPU (UNTESTED here: the build sandbox has no GPU); CPU path was smoke-tested with random weights.
"""
import argparse, json, os, collections
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
import fl, fl2, fl3, fl4
from fl import _dirichlet, _blur, SHIFTS

A = {}                                    # runtime settings
_CACHE = {}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def make_model():
    m = torchvision.models.efficientnet_b0(weights="DEFAULT" if A["pretrained"] else None)
    m.classifier[1] = nn.Linear(1280, A["nc"]); m.head_prefix = "classifier."
    return m.to(A["device"])


def load_arrays(name):
    if name in _CACHE: return _CACHE[name]
    if os.environ.get("SYNTH"):                                   # code-path test only
        X = np.random.rand(900, 28, 28).astype(np.float32); y = np.random.randint(0, A["nc"], 900)
    else:
        import medmnist
        ds = getattr(medmnist, medmnist.INFO[name]["python_class"])(split="train", download=True, size=28)
        X, y = ds.imgs.astype(np.float32) / 255.0, ds.labels.squeeze().astype(np.int64)
    X = torch.tensor(X); X = X.unsqueeze(1) if X.dim() == 3 else X.permute(0, 3, 1, 2)
    if X.shape[1] == 1: X = X.repeat(1, 3, 1, 1)
    _CACHE[name] = (X, y); return X, y


def _prep(x, shift, gen):
    """apply an optional simulated site shift in pixel space, resize, normalise"""
    N = len(x)
    if shift is not None:
        x = _blur(x.reshape(N * 3, 1, 28, 28), shift["blur"]).reshape(N, 3, 28, 28) * shift["gain"] + shift["bias"] + shift["noise"] * torch.randn(x.shape, generator=gen)
    x = F.interpolate(x.clamp(-1, 2), size=A["img"], mode="bilinear", align_corners=False)
    return ((x - MEAN) / STD).to(A["device"])


def make_federation(scenario, K, seed):
    X, y = load_arrays(A["dataset"]); rng = np.random.default_rng(seed); gen = torch.Generator().manual_seed(seed)
    sub = rng.choice(len(y), min(A["pool"], len(y)), replace=False); Xs, ys = X[sub], y[sub]
    ng = int(0.2 * len(sub)); perm = rng.permutation(len(sub)); gi, ci = perm[:ng], perm[ng:]       # 20% held out as GLOBAL test
    out = {k: [] for k in ("tr", "va", "te")}
    idxs, used = None, None
    # extreme skew can leave clients (almost) empty, which cannot be split into train/val/test: try the requested alpha, then relax it step by step
    for al in [A["alpha"]] + [x for x in (0.1, 0.2, 0.5, 1.0) if x > A["alpha"]]:
        for ms in (30, 15):
            try: idxs, _ = _dirichlet(ys[ci], K, A["nc"], al, rng, ms); used = al; break
            except RuntimeError: continue
        if idxs is not None: break
    if idxs is None: raise RuntimeError("partition failed even at alpha=1.0; raise --pool or lower --K")
    if used != A["alpha"]:
        print(f"WARNING: Dirichlet alpha={A['alpha']} infeasible (clients too small); using alpha={used}. Report this.", flush=True)
    A["alpha_used"] = used
    for k in range(K):
        ids = ci[rng.permutation(idxs[k])]; n = len(ids); t = torch.tensor(ys[ids])
        x = _prep(Xs[ids], SHIFTS[k % 3] if scenario == "mixed" else None, gen); t = t.to(A["device"])
        a, b = int(0.25 * n), int(0.35 * n)
        out["te"].append((x[:a], t[:a])); out["va"].append((x[a:b], t[a:b])); out["tr"].append((x[b:], t[b:]))
    # global test: in 'mixed' the three site shifts are spread evenly over it
    gx = Xs[gi]; gt = torch.tensor(ys[gi]).to(A["device"])
    parts = [_prep(gx[i::3], SHIFTS[i], gen) for i in range(3)] if scenario == "mixed" else [_prep(gx, None, gen)]
    order = np.concatenate([np.arange(len(gx))[i::3] for i in range(3)]) if scenario == "mixed" else np.arange(len(gx))
    out["gte"] = (torch.cat(parts), gt[torch.tensor(order, device=A["device"])])
    out["sizes"] = [len(d[0]) for d in out["tr"]]; out["groups"] = np.arange(K) % 3; out["alpha_used"] = used
    return out


def setup(a):
    A.update(dataset=a.dataset, scenario=a.scenario, pretrained=a.pretrained, device=a.device, img=a.img, pool=a.pool, nc=a.nc, alpha=a.alpha)
    for mod in (fl2, fl3, fl4):
        mod.CNN = make_model; mod.federation = make_federation


def baselines(K):
    return ([("fedprox", dict(mu=m)) for m in (0.01, 0.1)] + [("fedu", dict(Lk=v)) for v in (0.03, 0.1)] +
            [("mocha", dict(Lk=v)) for v in (2, 5)] + [("fedbn", {}), ("local", {}), ("fedavg", {})])


def pick(rows):
    d = collections.defaultdict(list)
    for r in rows: d[(r["name"], json.dumps(r["hp"], sort_keys=True))].append(r["val"])
    best = {}
    for (n, h), v in d.items():
        if n not in best or np.mean(v) > best[n][0]: best[n] = (np.mean(v), json.loads(h))
    return best


def main():
    p = argparse.ArgumentParser(); p.add_argument("stage", choices=["tune", "final"])
    p.add_argument("--dataset", default="pneumoniamnist"); p.add_argument("--scenario", default="label", choices=["label", "mixed"])
    p.add_argument("--pretrained", action="store_true"); p.add_argument("--device", default="cpu")
    p.add_argument("--img", type=int, default=64); p.add_argument("--pool", type=int, default=4000); p.add_argument("--K", type=int, default=10)
    p.add_argument("--rounds", type=int, default=20); p.add_argument("--nc", type=int, default=2); p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--tune_seeds", default="100,101"); p.add_argument("--final_seeds", default="30,31,32")
    p.add_argument("--out", default="real"); a = p.parse_args(); setup(a)
    K, tune_f, fin_f = a.K, f"{a.out}_{a.dataset}_{a.scenario}_tune.jsonl", f"{a.out}_{a.dataset}_{a.scenario}_final.jsonl"
    if a.stage == "tune":
        with open(tune_f, "a") as f:
            for s in map(int, a.tune_seeds.split(",")):
                for r in fl4.run_pla(a.scenario, s, rounds=a.rounds, K=K, lrs=(0.002, 0.005, 0.02, 0.05)):
                    f.write(json.dumps(r) + "\n")
                for m, hp in baselines(K):
                    r = fl3.run3(m, a.scenario, s, hp, rounds=a.rounds, K=K); r["name"] = m; f.write(json.dumps(r) + "\n")
                f.flush(); print("tuned seed", s, flush=True)
        return
    rows = [json.loads(l) for l in open(tune_f)]; best = pick(rows)
    lr_by = {(n.split("_")[1], "_".join(n.split("_")[2:])): h["lr_ft"] for n, (v, h) in best.items() if n.startswith("pla_") and "lr_ft" in h}
    s1 = max(("avg", "bn"), key=lambda s: best[f"pla_{s}_es_wise"][0]); print("stage-1 type for main method (by val):", s1)
    with open(fin_f, "a") as f:
        for s in map(int, a.final_seeds.split(",")):
            for r in fl4.run_pla(a.scenario, s, lr_by=lr_by, rounds=a.rounds, K=K): f.write(json.dumps(r) + "\n")
            for m, (v, hp) in ((m, best[m]) for m, _ in baselines(K) if m in best):
                r = fl3.run3(m, a.scenario, s, hp, rounds=a.rounds, K=K); r["name"] = m; f.write(json.dumps(r) + "\n")
            f.flush(); print("final seed", s, flush=True)
    R = collections.defaultdict(dict)
    for r in map(json.loads, open(fin_f)): R[r["name"]][r["seed"]] = r
    alias = {"PLA(main)": f"pla_{s1}_es_wise", "LP-FT(ref)": f"pla_{s1}_lpft"}
    for k, v in alias.items(): R[k] = R[v]
    print(f"\n{'method':12s}{'local acc':>16s}{'local bal':>16s}{'worst':>8s}{'GLOBAL acc':>12s}{'GLOBAL bal':>12s}")
    for m in ["fedavg", "fedprox", "fedu", "mocha", "fedbn", "local", "LP-FT(ref)", "PLA(main)"]:
        if m in R:
            d = R[m]; g = lambda k: (np.mean([d[s][k] for s in d]), np.std([d[s][k] for s in d], ddof=1) if len(d) > 1 else 0)
            ga = np.mean([d[s_]["gacc"] for s_ in d]) if all("gacc" in d[s_] for s_ in d) else float("nan")
            gb = np.mean([d[s_]["gbal"] for s_ in d]) if all("gbal" in d[s_] for s_ in d) else float("nan")
            print(f"{m:12s}{g('acc')[0]:9.3f}±{g('acc')[1]:.3f}{g('bal')[0]:9.3f}±{g('bal')[1]:.3f}{g('worst')[0]:8.3f}{ga:12.3f}{gb:12.3f}")
    print("paired PLA(main) - X (mean diff acc, bal.acc):")
    for o in ["LP-FT(ref)", "fedbn", "fedu", "mocha", "fedprox", "local"]:
        if o in R:
            ss = sorted(set(R[o]) & set(R["PLA(main)"]))
            print(f"  {o:11s}", [round(float(np.mean([R['PLA(main)'][s][k] - R[o][s][k] for s in ss])), 3) for k in ("acc", "bal")], f"n={len(ss)}")


if __name__ == "__main__":
    main()
