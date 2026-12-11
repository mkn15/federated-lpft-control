"""fl3: adaptive per-module personalisation (ours) + re-implemented modern baselines.

ours = 'adapt':  after local training, client k deploys  state_k = (1-lam_kg) * local_kg + lam_kg * shared_kg   per module
                 group g in {body, bn, head}. lam_kg is chosen ONLINE by the client's own VALIDATION loss over a small
                 grid (coordinate-wise, EMA-smoothed). FedBN, FedPer, Local are points of this family (lam in {0,1}).
                 shared_body source: 'avg' (global mean) | 'unif' (uniform over others) | 'upd' (cosine-update graph)
                 cal=1: balanced-softmax logit adjustment (+log prior_k) on the local loss, eval unadjusted.
flayer (re-implemented from the paper's description, no public code): head init = a_k*local + (1-a_k)*global with
        a_k = client's previous-round validation accuracy; body & BN = global. (No per-layer lr / upload masking.)
lpft   (Kumar et al. idea applied to PFL): FedAvg, then per client: linear-probe (head only) then full fine-tune.
sfmtl  (simplified re-implementation of selective FMTL): body & BN local; head mixed only inside Louvain communities of
        a cosine-similarity graph of head updates.
"""
import copy, json
import numpy as np, torch, torch.nn.functional as F, networkx as nx
import fl2
from fl2 import CNN, federation, local_train, evaluate, wavg, mix
from fl import key_groups, vec, put, Graph

OLD = {"local", "fedavg", "fedprox", "fedbn", "fedper", "fedu", "mocha", "ours"}
GRID = (0.0, 0.5, 1.0)


@torch.no_grad()
def val_loss(model, state, data):
    model.load_state_dict(state, strict=False); model.eval()
    X, y = data
    return F.cross_entropy(fl2.predict(model, X), y).item()


def interp(loc, shared, kg, lam):
    st = dict(loc)
    for g in kg:
        if lam[g] >= 1.0: put(st, kg[g], shared[g])
        elif lam[g] > 0.0: put(st, kg[g], (1 - lam[g]) * vec(loc, kg[g]) + lam[g] * shared[g])
    return st


def run3(method, scenario, seed, hp=None, rounds=20, K=12, epochs=2, lr=0.05, bs=32):
    if method in OLD:
        return fl2.run(method, scenario, seed, hp, rounds=rounds, K=K, epochs=epochs, lr=lr, bs=bs)
    hp = hp or {}
    fed = federation(scenario, K, seed)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed + 1)
    model = CNN(); kg = key_groups(model)
    init = {k: v.clone() for k, v in model.state_dict().items() if v.is_floating_point()}
    states = [copy.deepcopy(init) for _ in range(K)]
    sizes = fed["sizes"]; G = list(kg)
    arm = hp.get("src", "upd"); cal = hp.get("cal", 0); beta = hp.get("ema", 0.5)
    lam = [{g: 1.0 for g in G} for _ in range(K)]
    est = {g: Graph(K, tau=hp.get("tau", 0.3)) for g in G}
    S_head = Graph(K, tau=0.3); prev_acc = [0.0] * K
    adj = [None] * K
    if cal:
        for k in range(K):
            cnt = torch.bincount(fed["tr"][k][1], minlength=10).float() + 1.0
            adj[k] = torch.log(cnt / cnt.sum())
    comm = 0.0
    for m in range(rounds):
        before = [copy.deepcopy(s) for s in states]
        loc = [local_train(model, states[k], fed["tr"][k], epochs, lr, bs, gen, adj=adj[k]) for k in range(K)]
        if method == "adapt":
            sh = {}
            for g in G:
                W = torch.stack([vec(s, kg[g]) for s in loc])
                if g == "body" and arm == "unif":
                    U = ((torch.ones(K, K) - torch.eye(K)) / (K - 1)).to(W.device); sh[g] = 0.0 * W + (U @ W)
                elif g == "body" and arm == "upd":
                    B = torch.stack([vec(s, kg[g]) for s in before])
                    est[g].update(list(range(K)), W - B); A = est[g].build(list(range(K)))
                    has = (A.sum(1) > 0).float()[:, None]
                    sh[g] = has * (A @ W) + (1 - has) * wavg(W, sizes)          # no positive edge -> fall back to global mean
                else:
                    sh[g] = wavg(W, sizes).expand_as(W)
                comm += K * 2 * W.shape[1] * 4 / 1e3
            for k in range(K):
                shk = {g: sh[g][k] for g in G}
                cur = dict(lam[k])
                for g in G:                                                       # coordinate-wise, validation loss only
                    best, bl = cur[g], 1e9
                    for l in GRID:
                        c = dict(cur); c[g] = l
                        v = val_loss(model, interp(loc[k], shk, kg, c), fed["va"][k])
                        if v < bl - 1e-6: best, bl = l, v
                    cur[g] = (1 - beta) * lam[k][g] + beta * best
                lam[k] = cur
                states[k] = interp(loc[k], shk, kg, cur)
        elif method == "flayer":
            Wb = torch.stack([vec(s, kg["body"]) for s in loc]); Wn = torch.stack([vec(s, kg["bn"]) for s in loc])
            Wh = torch.stack([vec(s, kg["head"]) for s in loc])
            gb, gn, gh = wavg(Wb, sizes), wavg(Wn, sizes), wavg(Wh, sizes)
            for k in range(K):
                a = evaluate(model, loc[k], fed["va"][k])[0]
                st = dict(loc[k]); put(st, kg["body"], gb); put(st, kg["bn"], gn)
                put(st, kg["head"], a * vec(loc[k], kg["head"]) + (1 - a) * gh)
                states[k] = st
            comm += K * 2 * (Wb.shape[1] + Wn.shape[1] + Wh.shape[1]) * 4 / 1e3
        elif method == "lpft":
            Wall = {g: wavg(torch.stack([vec(s, kg[g]) for s in loc]), sizes) for g in G}
            for k in range(K):
                st = dict(loc[k])
                for g in G: put(st, kg[g], Wall[g])
                states[k] = st
            comm += K * 2 * sum(len(Wall[g]) for g in G) * 4 / 1e3
        elif method == "sfmtl":
            H = torch.stack([vec(s, kg["head"]) for s in loc]); Hb = torch.stack([vec(s, kg["head"]) for s in before])
            S_head.update(list(range(K)), H - Hb)
            Gr = nx.Graph(); Gr.add_nodes_from(range(K))
            for i in range(K):
                for j in range(i + 1, K):
                    w = 0.5 * (S_head.S[i, j] + S_head.S[j, i])
                    if w > 0: Gr.add_edge(i, j, weight=float(w))
            comms = nx.community.louvain_communities(Gr, weight="weight", seed=seed) if Gr.number_of_edges() else [{i} for i in range(K)]
            Hn = H.clone()
            for c in comms:
                idx = sorted(c)
                if len(idx) > 1:
                    mean = H[idx].mean(0)
                    for i in idx: Hn[i] = (1 - hp["alpha"]) * H[i] + hp["alpha"] * mean
            for k in range(K):
                st = dict(loc[k]); put(st, kg["head"], Hn[k]); states[k] = st
            comm += K * 2 * H.shape[1] * 4 / 1e3
        else:
            raise KeyError(method)
    if method == "lpft":
        for k in range(K):
            st = local_train(model, states[k], fed["tr"][k], 2, lr, bs, gen, head_only=True)           # linear probe
            states[k] = local_train(model, st, fed["tr"][k], 2, hp["lr_ft"], bs, gen)                  # then full FT
    va = [evaluate(model, states[k], fed["va"][k]) for k in range(K)]
    te = [evaluate(model, states[k], fed["te"][k]) for k in range(K)]
    acc = np.array([t[0] for t in te]); bal = np.array([t[1] for t in te])
    extra = {}
    if method == "adapt":
        extra = {g: float(np.mean([lam[k][g] for k in range(K)])) for g in G}
    gx = {}
    if "gte" in fed:
        _g = [evaluate(model, states[k], fed["gte"]) for k in range(K)]
        gx = dict(gacc=float(np.mean([t[0] for t in _g])), gbal=float(np.mean([t[1] for t in _g])))
    return dict(method=method, scenario=scenario, seed=seed, hp=hp, val=float(np.mean([v[0] for v in va])),
                acc=float(acc.mean()), bal=float(bal.mean()), worst=float(acc.min()), std=float(acc.std()),
                comm_mb=comm / 1e3, lam=extra, **gx)