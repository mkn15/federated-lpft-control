"""PLA = stage 1: FedAvg (or FedBN-style) ; stage 2 (local, no communication): linear probe -> fine-tune, with
validation-selected (a) fine-tune epochs (early stopping) and (b) per-module interpolation global<->fine-tuned.
Stage 1 is computed once per (scenario, seed, s1) and shared by every stage-2 variant (paired comparison)."""
import copy
import numpy as np, torch
from fl2 import CNN, federation, local_train, evaluate
from fl import key_groups, vec, put, wavg
from fl3 import val_loss, interp

L5 = (0.0, 0.25, 0.5, 0.75, 1.0)


def stage1(fed, s1, seed, rounds=20, K=12, epochs=2, lr=0.05, bs=32):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed + 1)
    model = CNN(); kg = key_groups(model)
    states = [{k: v.clone() for k, v in model.state_dict().items() if v.is_floating_point()} for _ in range(K)]
    shared = [] if s1 == "local" else ["body", "bn", "head"] if s1 == "avg" else ["body", "head"]
    for _ in range(rounds):
        loc = [local_train(model, states[k], fed["tr"][k], epochs, lr, bs, gen) for k in range(K)]
        for g in shared:
            G = wavg(torch.stack([vec(s, kg[g]) for s in loc]), fed["sizes"])
            for s in loc: put(s, kg[g], G)
        states = loc
    return model, kg, states


def stage2(model, kg, base, fed, variant, lr_ft, seed, K=12, bs=32, lr_probe=0.05, max_ep=6):
    gen = torch.Generator().manual_seed(seed + 7); out = []; lam_all = []
    for k in range(K):
        st0 = base[k]; tr, va = fed["tr"][k], fed["va"][k]
        st = local_train(model, st0, tr, 2, lr_probe, bs, gen, head_only=True)               # linear probe
        if variant in ("lpft", "wise"):
            ft = local_train(model, st, tr, 2, lr_ft, bs, gen)                                # plain LP-FT
        else:                                                                                  # early stopping on val loss
            best, bl, cur = st, val_loss(model, st, va), st
            for _ in range(max_ep):
                cur = local_train(model, cur, tr, 1, lr_ft, bs, gen)
                v = val_loss(model, cur, va)
                if v < bl - 1e-6: best, bl = cur, v
            ft = best
        if variant in ("wise", "es_wise"):                                                     # per-module interpolation
            sh = {g: vec(ft, kg[g]) for g in kg}; lam = {g: 1.0 for g in kg}
            for g in kg:
                bl, bv = 1e9, 1.0
                for l in L5:
                    c = dict(lam); c[g] = l
                    v = val_loss(model, interp(st0, sh, kg, c), va)
                    if v < bl - 1e-6: bl, bv = v, l
                lam[g] = bv
            lam_all.append(lam); ft = interp(st0, sh, kg, lam)
        out.append(ft)
    return out, lam_all


def score(model, states, fed, K=12):
    va = [evaluate(model, states[k], fed["va"][k]) for k in range(K)]
    te = [evaluate(model, states[k], fed["te"][k]) for k in range(K)]
    a = np.array([t[0] for t in te]); b = np.array([t[1] for t in te])
    out = dict(val=float(np.mean([v[0] for v in va])), acc=float(a.mean()), bal=float(b.mean()),
               worst=float(a.min()), std=float(a.std()))
    if "gte" in fed:                                   # personalised models evaluated on a held-out GLOBAL test set
        g = [evaluate(model, states[k], fed["gte"]) for k in range(K)]
        out["gacc"], out["gbal"] = float(np.mean([t[0] for t in g])), float(np.mean([t[1] for t in g]))
    return out


def run_pla(scenario, seed, lr_by=None, rounds=20, K=12, lrs=(0.002, 0.005, 0.02), variants=("lpft", "es", "wise", "es_wise"), stage1only=True, s1s=("avg", "bn")):
    """lr_by: {(s1,variant): lr} for final; None -> sweep all lrs (tuning)."""
    fed = federation(scenario, K, seed); recs = []
    for s1 in s1s:
        model, kg, base = stage1(fed, s1, seed, rounds, K)
        if stage1only:
            r = score(model, base, fed, K); recs.append(dict(name=f"pla_{s1}_stage1only", hp={}, scenario=scenario, seed=seed, **r))
        for variant in variants:
            for lr in (lrs if lr_by is None else (lr_by[(s1, variant)],)):
                out, lam = stage2(model, kg, base, fed, variant, lr, seed, K)
                r = score(model, out, fed, K)
                if lam: r["lam"] = {g: float(np.mean([l[g] for l in lam])) for g in kg}
                recs.append(dict(name=f"pla_{s1}_{variant}", hp=dict(lr_ft=lr), scenario=scenario, seed=seed, **r))
    return recs
