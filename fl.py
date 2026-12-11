"""DG-FMTL: Decoupled-Graph Federated Multi-Task Learning  (+ baselines)

One model-agnostic simulator. Parameters are split by MODULE TYPE, so the same
code works for the small proxy CNN used here and for torchvision's
EfficientNet-B0 (head prefix "classifier."):

    bn    : every BatchNorm module (affine params AND running stats)
    head  : the final classifier
    body  : everything else (convs, SE blocks, ...)

Methods (identical local training, data, sampling and evaluation):
  local      no communication
  fedavg     average everything; deploy the global model
  fedavg_ft  fedavg, then each client fine-tunes the global model locally
  fedprox    fedavg + proximal term
  fedbn      body+head averaged, BN stays local                    (Li et al. 2021)
  fedper     body+BN averaged, head stays local                    (Arivazhagan 2019)
  fedu       FMTL: personalised full models, uniform-graph Laplacian step
             (server-side normalised form -- approximates Dinh et al.; verify
              against serverFedU.py in the official repo before citing numbers)
  dg         OURS: body averaged, BN local, head mixed over a LEARNED graph
  dg_unif    ablation: same, but uniform graph           (is the graph useful?)
  dg_a0      ablation: same, head purely local           (is head-mixing useful?)
  dg_bng     ablation: same, but BN also averaged        (is local BN useful?)

Server-side graph step (rows of A sum to 1):  h_k <- (1-a) h_k + a * sum_j A_kj h_j
Graph = EMA of cosine similarity between clients' HEAD UPDATE directions; only
positive edges survive (negative-transfer guard), then softmax(S / tau).
No neighbour models are ever sent to clients: traffic = FedAvg-level.
"""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits

torch.set_num_threads(1)

# ------------------------------------------------------------------ model ---
class SmallCNN(nn.Module):
    head_prefix = "fc."

    def __init__(self, nc=10):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16)
        self.c2, self.b2 = nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32)
        self.c3, self.b3 = nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64)
        self.fc = nn.Linear(64, nc)

    def forward(self, x):
        x = F.relu(self.b1(self.c1(x)))
        x = F.max_pool2d(F.relu(self.b2(self.c2(x))), 2)
        x = F.relu(self.b3(self.c3(x)))
        return self.fc(x.mean((2, 3)))


def key_groups(model):
    mods = dict(model.named_modules())
    g = {"bn": [], "head": [], "body": []}
    for k, v in model.state_dict().items():
        if not v.is_floating_point():
            continue
        if isinstance(mods[k.rsplit(".", 1)[0]], nn.modules.batchnorm._BatchNorm):
            g["bn"].append(k)
        elif k.startswith(model.head_prefix):
            g["head"].append(k)
        else:
            g["body"].append(k)
    return g


def vec(state, keys):
    return torch.cat([state[k].reshape(-1) for k in keys])


def put(state, keys, v):
    o = 0
    for k in keys:
        n = state[k].numel()
        state[k] = v[o:o + n].view_as(state[k]).clone()
        o += n


# ------------------------------------------------------------------- data ---
LABEL_ALPHA = 0.1   # chosen so FedAvg is NOT at the accuracy ceiling (see README)
SHIFTS = [  # per-institution "scanner" shift: blur, contrast, brightness, noise
    dict(blur=0.0, gain=1.0, bias=0.00, noise=0.00),
    dict(blur=0.8, gain=0.6, bias=0.25, noise=0.00),
    dict(blur=0.0, gain=1.3, bias=-0.10, noise=0.20),
    dict(blur=0.5, gain=0.8, bias=0.10, noise=0.10),
]


def _blur(x, sigma):
    if sigma <= 0:
        return x
    r = torch.arange(-1, 2).float()
    k1 = torch.exp(-(r ** 2) / (2 * sigma ** 2)); k1 = k1 / k1.sum()
    return F.conv2d(x, (k1[:, None] * k1[None, :])[None, None], padding=1)


def _dirichlet(y, K, C, alpha, rng, min_size):
    for _ in range(500):
        idxs = [[] for _ in range(K)]
        for c in range(C):
            ic = rng.permutation(np.where(y == c)[0])
            p = rng.dirichlet(np.repeat(alpha, K))
            for k, part in enumerate(np.split(ic, (np.cumsum(p) * len(ic)).astype(int)[:-1])):
                idxs[k].extend(part.tolist())
        if min(map(len, idxs)) >= min_size:
            return idxs, np.zeros(K, int)
    raise RuntimeError("partition failed")


def _clustered(y, K, C, groups, intra_alpha, skew, rng, min_size):
    for _ in range(500):
        goc = rng.permutation(np.arange(K) % groups)          # group of client
        gcl = np.empty(C, int); gcl[rng.permutation(C)] = np.arange(C) % groups
        idxs = [[] for _ in range(K)]
        for c in range(C):
            ic = rng.permutation(np.where(y == c)[0])
            share = np.full(groups, (1 - skew) / (groups - 1)); share[gcl[c]] = skew
            parts = np.split(ic, (np.cumsum(share) * len(ic)).astype(int)[:-1])
            for g in range(groups):
                mem = np.where(goc == g)[0]
                p = rng.dirichlet(np.repeat(intra_alpha, len(mem)))
                for k, part in zip(mem, np.split(parts[g], (np.cumsum(p) * len(parts[g])).astype(int)[:-1])):
                    idxs[k].extend(part.tolist())
        if min(map(len, idxs)) >= min_size:
            return idxs, goc
    raise RuntimeError("partition failed")


def build_federation(scenario, K, seed):
    """scenario 'label'      : Dirichlet(LABEL_ALPHA) label skew, no feature shift
       scenario 'structured' : 3 institutions, each owning most of some classes,
                               each with its own feature shift (the multi-site case)"""
    X, y = load_digits(return_X_y=True)
    X = torch.tensor(X, dtype=torch.float32).view(-1, 1, 8, 8) / 16.0
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    if scenario == "label":
        idxs, grp = _dirichlet(y, K, 10, LABEL_ALPHA, rng, 45)
    else:
        idxs, grp = _clustered(y, K, 10, 3, 1.0, 0.8, rng, 45)
    out = {k: [] for k in ("tr", "va", "te")}
    for k in range(K):
        ids = rng.permutation(idxs[k]); n = len(ids)
        x, t = X[ids], torch.tensor(y[ids])
        if scenario == "structured":
            s = SHIFTS[grp[k]]
            x = _blur(x, s["blur"]) * s["gain"] + s["bias"] + s["noise"] * torch.randn(x.shape, generator=gen)
        n_te, n_va = int(0.2 * n), int(0.1 * n)
        out["te"].append((x[:n_te], t[:n_te]))
        out["va"].append((x[n_te:n_te + n_va], t[n_te:n_te + n_va]))
        out["tr"].append((x[n_te + n_va:], t[n_te + n_va:]))
    out["sizes"] = [len(d[0]) for d in out["tr"]]
    out["groups"] = grp
    return out


# ------------------------------------------------------------------ local ---
def local_train(model, state, data, epochs, lr, bs, gen, prox=None):
    model.load_state_dict(state, strict=False)
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    X, y = data
    ref = None
    if prox is not None:
        mu, ref = prox
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=gen)
        batches = [perm[i:i + bs] for i in range(0, len(X), bs)]
        batches = [b for b in batches if len(b) >= 2] or [perm]
        for b in batches:
            opt.zero_grad()
            loss = F.cross_entropy(model(X[b]), y[b])
            if ref is not None:
                loss = loss + (mu / 2) * sum(((p - ref[n]) ** 2).sum()
                                             for n, p in model.named_parameters() if n in ref)
            loss.backward()
            opt.step()
    return {k: v.detach().clone() for k, v in model.state_dict().items() if v.is_floating_point()}


@torch.no_grad()
def accuracy(model, state, data):
    model.load_state_dict(state, strict=False)
    model.eval()
    X, y = data
    return (model(X).argmax(1) == y).float().mean().item()


# ----------------------------------------------------------------- server ---
def wavg(W, sizes):
    w = torch.tensor(sizes, dtype=W.dtype, device=W.device)
    return (W * (w / w.sum())[:, None]).sum(0)


def uniform_graph(n):
    return (torch.ones(n, n) - torch.eye(n)) / max(n - 1, 1)


def lap_step(W, A, alpha):
    has = (A.sum(1) > 0).to(W.dtype)
    return W + (alpha * has)[:, None] * (A @ W - W)


class Graph:
    def __init__(self, K, beta=0.5, tau=0.2):
        self.S = np.zeros((K, K)); self.seen = np.zeros((K, K), bool)
        self.beta, self.tau = beta, tau

    def update(self, ids, deltas):
        C = (F.normalize(deltas, dim=1) @ F.normalize(deltas, dim=1).T).numpy()
        for a, i in enumerate(ids):
            for b, j in enumerate(ids):
                if i != j:
                    self.S[i, j] = C[a, b] if not self.seen[i, j] else \
                        (1 - self.beta) * self.S[i, j] + self.beta * C[a, b]
                    self.seen[i, j] = True

    def build(self, ids):
        n = len(ids); A = torch.zeros(n, n)
        for a, i in enumerate(ids):
            cand = [(self.S[i, j], b) for b, j in enumerate(ids) if j != i and self.S[i, j] > 0]
            if cand:
                s = np.array([c[0] for c in cand]) / self.tau
                w = np.exp(s - s.max()); w /= w.sum()
                for (_, b), wi in zip(cand, w):
                    A[a, b] = float(wi)
        return A


# ---------------------------------------------------------------- methods ---
ALL = ["body", "bn", "head"]
METHODS = {
    "local":     dict(shared=[]),
    "fedavg":    dict(shared=ALL),
    "fedavg_ft": dict(shared=ALL, ft=True),
    "fedprox":   dict(shared=ALL, prox=True),
    "fedbn":     dict(shared=["body", "head"]),
    "fedper":    dict(shared=["body", "bn"]),
    "fedu":      dict(shared=[], mix_all=True),
    "dg":        dict(shared=["body"], head="graph"),
    "dg_unif":   dict(shared=["body"], head="uniform"),
    "dg_a0":     dict(shared=["body"]),
    "dg_bng":    dict(shared=["body", "bn"], head="graph"),
}


def run(method, scenario, seed, hp=None, rounds=30, K=12, subusers=1.0,
        epochs=2, lr=0.05, bs=16, ft_epochs=2):
    hp, cfg = hp or {}, METHODS[method]
    fed = build_federation(scenario, K, seed)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    rng = np.random.default_rng(seed + 2)
    model = SmallCNN()
    init = {k: v.clone() for k, v in model.state_dict().items() if v.is_floating_point()}
    kg = key_groups(model)
    all_keys = kg["body"] + kg["bn"] + kg["head"]
    states = [copy.deepcopy(init) for _ in range(K)]
    shared = cfg["shared"]
    G = {g: vec(init, kg[g]) for g in shared}
    hmode = cfg.get("head")
    est = Graph(K, tau=hp.get("tau", 0.2)) if hmode == "graph" else None
    comm_groups = set(shared) | ({"head"} if hmode in ("graph", "uniform") else set())
    if cfg.get("mix_all"):
        comm_groups = set(ALL)
    per_client_kb = 2 * sum(len(vec(init, kg[g])) for g in comm_groups) * 4 / 1e3
    nS = max(2, int(round(subusers * K)))

    def deployed(k):
        st = dict(states[k])
        for g in shared:
            put(st, kg[g], G[g])
        return st

    log = dict(val=[], test=[], comm_kb=[])
    comm = 0.0
    for m in range(rounds):
        S = sorted(rng.choice(K, size=min(nS, K), replace=False).tolist())
        hb = []
        for k in S:
            for g in shared:
                put(states[k], kg[g], G[g])
            hb.append(vec(states[k], kg["head"]))
            prox = None
            if cfg.get("prox"):
                prox = (hp["mu"], {n: states[k][n].clone() for g in shared for n in kg[g]})
            states[k] = local_train(model, states[k], fed["tr"][k], epochs, lr, bs, gen, prox)
        sz = [fed["sizes"][k] for k in S]
        for g in shared:
            G[g] = wavg(torch.stack([vec(states[k], kg[g]) for k in S]), sz)
        if cfg.get("mix_all"):
            W = torch.stack([vec(states[k], all_keys) for k in S])
            W = lap_step(W, uniform_graph(len(S)), torch.full((len(S),), hp["alpha"]))
            for i, k in enumerate(S):
                put(states[k], all_keys, W[i])
        elif hmode in ("graph", "uniform"):
            H = torch.stack([vec(states[k], kg["head"]) for k in S])
            if hmode == "graph":
                est.update(S, H - torch.stack(hb)); A = est.build(S)
            else:
                A = uniform_graph(len(S))
            H = lap_step(H, A, torch.full((len(S),), hp["alpha"]))
            for i, k in enumerate(S):
                put(states[k], kg["head"], H[i])
        comm += per_client_kb * len(S)

        va = [accuracy(model, deployed(k), fed["va"][k]) for k in range(K)]
        te = [accuracy(model, deployed(k), fed["te"][k]) for k in range(K)]
        log["val"].append(float(np.mean(va))); log["test"].append(float(np.mean(te)))
        log["comm_kb"].append(comm)

    if cfg.get("ft"):  # fedavg + local fine-tune at the end
        te = []
        for k in range(K):
            st = local_train(model, deployed(k), fed["tr"][k], ft_epochs, lr, bs, gen)
            te.append(accuracy(model, st, fed["te"][k]))
    return dict(method=method, scenario=scenario, seed=seed, hp=hp,
                test_mean=float(np.mean(te)), test_worst=float(np.min(te)),
                test_std=float(np.std(te)), test_clients=[float(t) for t in te],
                val_last3=float(np.mean(log["val"][-3:])), curve_test=log["test"],
                curve_val=log["val"], comm_kb=comm, params=dict(
                    body=len(vec(init, kg["body"])), bn=len(vec(init, kg["bn"])),
                    head=len(vec(init, kg["head"]))))
