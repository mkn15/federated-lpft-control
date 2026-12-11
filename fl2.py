"""PG-FMTL simulator: faithful FedU / MOCHA / FedProx baselines + a module-wise personalised family.

Everything uses the SAME data, local trainer, rounds, and evaluation.
Parameters are split by MODULE TYPE (bn / head / body) so the code ports to torchvision EfficientNet-B0
(head prefix "classifier.").

Group spec (per module group):  "local" | "avg" | ("graph", src, alpha, tau)
  avg                      size-weighted average, broadcast (FedAvg for that group)
  graph  src="upd"         W <- (1-a) W + a A W,  A = softmax_tau of EMA cosine of that group's UPDATE directions
                           (positive edges only, no self edge)  -- server-side, nothing extra sent to clients
  graph  src="bnstat"      A = softmax(-||z_k - z_j||^2 / tau), z = standardised BN running stats (incl. self edge):
                           clients whose feature statistics (scanner/protocol shift) agree share more
  graph  src="unif"        uniform over the other clients
FedBN = body avg, bn local, head avg.   FedPer = body avg, bn avg, head local.
"""
import copy, gzip, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FREEZE_BN = False   # True: BatchNorm running statistics are frozen during every local training (affine parameters still train)
from fl import key_groups, vec, put, wavg, _blur, _dirichlet, _clustered, SHIFTS, Graph

torch.set_num_threads(1)
_FASH = {}


def pool():
    if not _FASH:
        z = np.load("/home/claude/pgfmtl/fashion14.npz")
        _FASH["X"], _FASH["y"] = torch.tensor(z["X"].astype(np.float32)).unsqueeze(1), z["y"].astype(np.int64)
    return _FASH["X"], _FASH["y"]


class CNN(nn.Module):
    head_prefix = "fc."

    def __init__(self, c=(8, 16, 32), nc=10):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(1, c[0], 3, padding=1), nn.BatchNorm2d(c[0])
        self.c2, self.b2 = nn.Conv2d(c[0], c[1], 3, padding=1), nn.BatchNorm2d(c[1])
        self.c3, self.b3 = nn.Conv2d(c[1], c[2], 3, padding=1), nn.BatchNorm2d(c[2])
        self.fc = nn.Linear(c[2], nc)

    def forward(self, x):
        x = F.relu(self.b1(self.c1(x)))
        x = F.max_pool2d(F.relu(self.b2(self.c2(x))), 2)
        x = F.relu(self.b3(self.c3(x)))
        return self.fc(x.mean((2, 3)))


def federation(scenario, K, seed, n_pool=8000):
    """label: Dirichlet(0.1) label skew.  structured: 3 institutions (own class mix + own feature shift)."""
    X, y = pool()
    rng = np.random.default_rng(seed); gen = torch.Generator().manual_seed(seed)
    sub = rng.choice(len(y), n_pool, replace=False)
    Xs, ys = X[sub], y[sub]
    if scenario in ("label", "mixed"):
        idxs, grp = _dirichlet(ys, K, 10, 0.1, rng, 100)
        if scenario == "mixed":
            grp = np.arange(K) % 3                      # feature shift WITHOUT class-cluster structure
    else:
        idxs, grp = _clustered(ys, K, 10, 3, 1.0, 0.8, rng, 100)
    out = {k: [] for k in ("tr", "va", "te")}
    for k in range(K):
        ids = rng.permutation(idxs[k]); n = len(ids)
        x, t = Xs[ids], torch.tensor(ys[ids])
        if scenario in ("structured", "mixed"):
            s = SHIFTS[grp[k]]
            x = _blur(x, s["blur"]) * s["gain"] + s["bias"] + s["noise"] * torch.randn(x.shape, generator=gen)
        a, b = int(0.25 * n), int(0.35 * n)
        out["te"].append((x[:a], t[:a])); out["va"].append((x[a:b], t[a:b])); out["tr"].append((x[b:], t[b:]))
    out["sizes"] = [len(d[0]) for d in out["tr"]]; out["groups"] = grp
    return out


def local_train(model, state, data, epochs, lr, bs, gen, prox=None, extra=None, adj=None, head_only=False):
    model.load_state_dict(state, strict=False); model.train()
    if FREEZE_BN:
        for _m in model.modules():
            if isinstance(_m, nn.modules.batchnorm._BatchNorm): _m.eval()
    params = [p for n, p in model.named_parameters() if (not head_only or n.startswith(model.head_prefix))]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9)
    X, y = data
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=gen)
        bat = [perm[i:i + bs] for i in range(0, len(X), bs)]
        bat = [b for b in bat if len(b) >= 2] or [perm]
        for b in bat:
            opt.zero_grad()
            out = model(X[b])
            loss = F.cross_entropy(out + adj if adj is not None else out, y[b])
            if prox is not None:
                mu, ref = prox
                loss = loss + (mu / 2) * sum(((p - ref[n]) ** 2).sum() for n, p in model.named_parameters() if n in ref)
            if extra is not None:
                loss = loss + extra(model)
            loss.backward(); opt.step()
    return {k: v.detach().clone() for k, v in model.state_dict().items() if v.is_floating_point()}


@torch.no_grad()
def predict(model, X, chunk=256):
    return torch.cat([model(X[i:i + chunk]) for i in range(0, len(X), chunk)])


@torch.no_grad()
def evaluate(model, state, data):
    model.load_state_dict(state, strict=False); model.eval()
    X, y = data
    p = predict(model, X).argmax(1)
    acc = (p == y).float().mean().item()
    rec = [(p[y == c] == c).float().mean().item() for c in y.unique().tolist()]
    return acc, float(np.mean(rec))          # accuracy, balanced accuracy (classes present)


# ------------------------------------------------------------- server ops ---
def bnstat_graph(states, kg, tau):
    ks = [k for k in kg["bn"] if "running_mean" in k or "running_var" in k]
    Z = torch.stack([vec(s, ks) for s in states])
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-6)
    D = torch.cdist(Z, Z) ** 2 / Z.shape[1]
    A = torch.softmax(-D / tau, dim=1)
    return A


def mix(W, A, alpha):
    return (1 - alpha) * W + alpha * (A @ W)


# ---------------------------------------------------------------- methods ---
def spec_for(method, hp):
    G = lambda src, a, t: ("graph", src, a, t)
    if method == "local":   return dict(body="local", bn="local", head="local")
    if method == "fedavg":  return dict(body="avg", bn="avg", head="avg")
    if method == "fedprox": return dict(body="avg", bn="avg", head="avg", prox=hp["mu"])
    if method == "fedbn":   return dict(body="avg", bn="local", head="avg")
    if method == "fedper":  return dict(body="avg", bn="avg", head="local")
    if method == "fedu":    return dict(fedu=hp["Lk"])              # paper update, official graph / coefficient
    if method == "mocha":   return dict(mocha=hp["Lk"])             # official LocalUpdateMTL regulariser
    if method == "ours":    # module-wise personalised family; hp picks the member
        f = lambda p: hp[p + "src"] if hp[p + "src"] in ("avg", "local") else G(hp[p + "src"], hp[p + "alpha"], hp[p + "tau"])
        return dict(body=f("b"), bn="local", head=f("h"))
    raise KeyError(method)


def run(method, scenario, seed, hp=None, rounds=20, K=12, epochs=2, lr=0.05, bs=32):
    hp = hp or {}; spec = spec_for(method, hp)
    fed = federation(scenario, K, seed)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed + 1); rng = np.random.default_rng(seed + 2)
    model = CNN(); kg = key_groups(model)
    init = {k: v.clone() for k, v in model.state_dict().items() if v.is_floating_point()}
    states = [copy.deepcopy(init) for _ in range(K)]
    sizes = fed["sizes"]
    ests = {g: Graph(K, tau=(spec[g][3] if isinstance(spec.get(g), tuple) else 0.2)) for g in kg if isinstance(spec.get(g), tuple) and spec[g][1] == "upd"}
    if "fedu" in spec:                       # official FedU server: random symmetric graph, thresholded at .25
        b = rng.uniform(0, 1, (K, K)); b = (b + b.T) / 2; b[b < 0.25] = 0; alk = b
    names_p = [n for n, _ in model.named_parameters()]
    head_keys = kg["head"]
    comm_kb = 0.0
    sh = {g: (spec[g] != "local") for g in kg} if "fedu" not in spec and "mocha" not in spec else {}
    for m in range(rounds):
        before = [copy.deepcopy(s) for s in states]
        for k in range(K):
            prox = extra = None
            if "prox" in spec:
                prox = (spec["prox"], {n: states[k][n].clone() for g in kg for n in kg[g] if spec[g] == "avg"})
            if "mocha" in spec:
                Hs = torch.stack([vec(s, head_keys) for s in before])          # d x m snapshot (m rows here)
                Lk = spec["mocha"]; d = Hs.shape[1]; f = int(math.log10(d) + 1) + 1
                lam = Lk ** (-f); mm = K; chunk = 50
                om = ((torch.eye(mm) - torch.ones(mm, mm) / mm)).to(Hs.device) ** 2          # elementwise square, as in official code
                def extra(model, k=k, Hs=Hs, lam=lam, om=om, d=d):
                    own = torch.cat([model.get_parameter(n.rsplit('.', 1)[0] + '.' + n.rsplit('.', 1)[1]).reshape(-1) for n in head_keys])
                    cols = [Hs[j] if j != k else own for j in range(mm)]
                    W = torch.stack(cols, 1)
                    reg = (W ** 2).sum()
                    for i in range(d // chunk):
                        x = W[i * chunk:(i + 1) * chunk]
                        reg = reg + (x @ om @ x.T).trace()
                    return lam * reg
            states[k] = local_train(model, states[k], fed["tr"][k], epochs, lr, bs, gen, prox, extra)
        # ---------------- server step ----------------
        if "fedu" in spec:
            c = 0.5 * lr * spec["fedu"] * 1.0 * epochs                       # 0.5 * lr * L_k * beta * local_epochs
            pk = [k for k in states[0] if k in set(names_p)]                 # parameters only (BN buffers stay local)
            for k in range(K):                                               # sequential, in place, as in userFedU
                avg = sum(alk[k, l] * (vec(states[k], pk) - vec(states[l], pk)) for l in range(K) if l != k)
                put(states[k], pk, vec(states[k], pk) - c * avg)
            comm_kb += K * 2 * len(vec(states[0], pk)) * 4 / 1e3
        elif "mocha" in spec:
            comm_kb += K * 2 * len(vec(states[0], head_keys)) * 4 / 1e3
        else:
            for g in kg:
                s = spec[g]
                if s == "local":
                    continue
                W = torch.stack([vec(st, kg[g]) for st in states])
                if s == "avg":
                    Wn = wavg(W, sizes).expand_as(W)
                else:
                    _, src, a, tau = s
                    if src == "upd":
                        B = torch.stack([vec(st, kg[g]) for st in before])
                        ests[g].update(list(range(K)), W - B); A = ests[g].build(list(range(K)))
                        has = (A.sum(1) > 0).float()[:, None]; Wn = W + a * has * (A @ W - W)
                    elif src == "bnstat":
                        Wn = mix(W, bnstat_graph(states, kg, tau), a)
                    else:
                        U = ((torch.ones(K, K) - torch.eye(K)) / (K - 1)).to(W.device); Wn = mix(W, U, a)
                for i in range(K):
                    put(states[i], kg[g], Wn[i])
                comm_kb += K * 2 * len(vec(states[0], kg[g])) * 4 / 1e3          # parameters, not tensors (fixes an under-count in earlier versions)
    va = [evaluate(model, states[k], fed["va"][k]) for k in range(K)]
    te = [evaluate(model, states[k], fed["te"][k]) for k in range(K)]
    acc = np.array([t[0] for t in te]); bal = np.array([t[1] for t in te])
    gx = {}
    if "gte" in fed:
        _g = [evaluate(model, states[k], fed["gte"]) for k in range(K)]
        gx = dict(gacc=float(np.mean([t[0] for t in _g])), gbal=float(np.mean([t[1] for t in _g])))
    return dict(method=method, scenario=scenario, seed=seed, hp=hp, val=float(np.mean([v[0] for v in va])),
                acc=float(acc.mean()), bal=float(bal.mean()), worst=float(acc.min()), std=float(acc.std()),
                comm_mb=comm_kb / 1e3, **gx)