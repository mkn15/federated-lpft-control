"""Round 3: proximal (trust-region) fine-tuning + partial prior correction on top of LP-FT. Stage 1 shared across arms (paired)."""
import numpy as np, torch
from fl2 import federation, local_train, predict
from fl4 import stage1
TAUS = (0.0, 0.25, 0.5)


def stage2_prox(model, base, fed, lr_ft, mu, seed, K=12, bs=32):
    gen = torch.Generator().manual_seed(seed + 7); out = []
    names = {n for n, _ in model.named_parameters()}
    for k in range(K):
        tr = fed["tr"][k]
        st = local_train(model, base[k], tr, 2, 0.05, bs, gen, head_only=True)                  # linear probe
        prox = None if mu == 0 else (mu, {n: st[n].clone() for n in names})                      # anchor = probed state
        out.append(local_train(model, st, tr, 2, lr_ft, bs, gen, prox=prox))
    return out


def _m(model, st, data, tau, lp):
    model.load_state_dict(st, strict=False); model.eval(); X, y = data
    with torch.no_grad(): p = (predict(model, X) - tau * lp).argmax(1)
    rec = [(p[y == c] == c).float().mean().item() for c in y.unique().tolist()]
    return (p == y).float().mean().item(), float(np.mean(rec))


def score_pc(model, states, fed, K=12, nc=10):
    """returns dict for tau=0 and for per-client validation-chosen tau"""
    lps = []
    for k in range(K):
        c = torch.bincount(fed["tr"][k][1], minlength=nc).float() + 1.0; lps.append(torch.log(c / c.sum()).to(fed["tr"][k][1].device))
    plain = dict(va=[], te=[], g=[]); pc = dict(va=[], te=[], tau=[], g=[])
    for k in range(K):
        va = [_m(model, states[k], fed["va"][k], t, lps[k]) for t in TAUS]
        te = [_m(model, states[k], fed["te"][k], t, lps[k]) for t in TAUS]
        i = max(range(len(TAUS)), key=lambda j: (0.5 * (va[j][0] + va[j][1]), -TAUS[j]))
        plain["va"].append(va[0]); plain["te"].append(te[0]); pc["va"].append(va[i]); pc["te"].append(te[i]); pc["tau"].append(TAUS[i])
        if "gte" in fed:                                                                          # held-out GLOBAL test, same tau as chosen on validation
            plain["g"].append(_m(model, states[k], fed["gte"], 0.0, lps[k])); pc["g"].append(_m(model, states[k], fed["gte"], TAUS[i], lps[k]))
    f = lambda d: dict(val=float(np.mean([x[0] for x in d["va"]])), acc=float(np.mean([x[0] for x in d["te"]])),
                       bal=float(np.mean([x[1] for x in d["te"]])), worst=float(min(x[0] for x in d["te"])),
                       **({"gacc": float(np.mean([x[0] for x in d["g"]])), "gbal": float(np.mean([x[1] for x in d["g"]]))} if d["g"] else {}))
    a, b = f(plain), f(pc); b["mean_tau"] = float(np.mean(pc["tau"])); return a, b


def run_reg(scenario, seed, lr_ft, mus, K=12, rounds=20):
    fed = federation(scenario, K, seed); model, kg, base = stage1(fed, "avg", seed, rounds, K); recs = []
    for mu in mus:
        out = stage2_prox(model, base, fed, lr_ft, mu, seed, K)
        a, b = score_pc(model, out, fed, K)
        recs.append(dict(name="lpft" if mu == 0 else "prox", hp=dict(mu=mu), scenario=scenario, seed=seed, **a))
        recs.append(dict(name="pc_lpft" if mu == 0 else "pc_prox", hp=dict(mu=mu), scenario=scenario, seed=seed, **b))
    return recs
