"""Colab driver: LP-FT (+ partial prior correction) vs FedAvg / FedProx / FedU / MOCHA / FedBN / Local on MedMNIST + EfficientNet-B0.
Same protocol as the proxy study: hyper-parameters on VALIDATION (tune seeds), results on separate final seeds, paired differences vs LP-FT.
  python colab_run.py tune  --dataset pneumoniamnist --scenario label --pretrained --device cuda
  python colab_run.py final --dataset pneumoniamnist --scenario label --pretrained --device cuda
Both stages append to jsonl files and are RESUMABLE (finished (seed) blocks are skipped)."""
import argparse, json, os, collections, types
import numpy as np
from scipy import stats
import real_run as rr, fl2, fl3, fl4, fl5

def parse():
    p = argparse.ArgumentParser(); p.add_argument("stage", choices=["tune", "final", "diag", "sweep"]); p.add_argument("--bn", default="train", choices=["frozen", "train"])   # "frozen" was tested and collapses every method; kept only for reference
    p.add_argument("--dataset", default="pneumoniamnist"); p.add_argument("--scenario", default="label", choices=["label", "mixed"])
    p.add_argument("--pretrained", action="store_true"); p.add_argument("--device", default="cuda")
    p.add_argument("--img", type=int, default=64); p.add_argument("--pool", type=int, default=5000); p.add_argument("--K", type=int, default=10)
    p.add_argument("--rounds", type=int, default=10); p.add_argument("--nc", type=int, default=2); p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--tune_seeds", default="100,101,102,103,104,105,106,107"); p.add_argument("--final_seeds", default="40,41,42,43,44,45,46,47,48,49")
    p.add_argument("--n_tune", type=int, default=2); p.add_argument("--n_final", type=int, default=5)
    p.add_argument("--strict_alpha", action="store_true")   # skip seeds where the requested alpha is infeasible (instead of silently relaxing it)
    p.add_argument("--lrs", default="0.002,0.005,0.01"); p.add_argument("--lr1", default="0.003,0.01,0.03"); p.add_argument("--mus", default="0.001,0.01,0.1")   # lr1 = federated-round SGD lr (0.05 collapses pretrained EfficientNet)
    p.add_argument("--Lk_u", default="0.01,0.03,0.1"); p.add_argument("--Lk_m", default="2,5,10")
    p.add_argument("--max_ext", type=int, default=2)   # max automatic grid extensions per hyper-parameter (each x3 or /3)
    p.add_argument("--primary_n", type=int, default=5); p.add_argument("--pools", default="1000,2500,4700"); p.add_argument("--sweep_prefix", default="sweep")   # used by the "sweep" report stage only
    p.add_argument("--baselines", default="fedprox,fedu,mocha,fedbn,local"); p.add_argument("--out", default="colab_out")
    return p.parse_args()

def fl(s): return [float(x) for x in s.split(",") if x]

def grid(a):
    g = {"fedprox": [dict(mu=m) for m in fl(a.mus)], "fedu": [dict(Lk=v) for v in fl(a.Lk_u)], "mocha": [dict(Lk=v) for v in fl(a.Lk_m)],
         "fedbn": [{}], "local": [{}]}
    return {k: g[k] for k in a.baselines.split(",") if k}

def seed_block(a, seed, lrs, bl_grid, lr1s, lrs_loc=None, ctrl=True):
    fed = rr.make_federation(a.scenario, a.K, seed); recs = []; au = fed.get("alpha_used")
    def add(**kw): recs.append(dict(scenario=a.scenario, seed=seed, alpha_used=au, **kw))
    for l1 in lr1s:
        model, kg, base = fl4.stage1(fed, "avg", seed, a.rounds, a.K, lr=l1)            # FedAvg stage 1 (shared by every LP-FT arm)
        cm = a.rounds * a.K * 2 * len(fl2.vec(base[0], kg["body"] + kg["bn"] + kg["head"])) * 4 / 1e6   # MB, parameters up + down
        add(name="fedavg", hp=dict(lr1=l1), comm_mb=cm, **fl4.score(model, base, fed, a.K))
        for lr in lrs:
            out, _ = fl4.stage2(model, kg, base, fed, "lpft", lr, seed, a.K)
            plain, pc = fl5.score_pc(model, out, fed, a.K, a.nc)
            add(name="lpft", hp=dict(lr_ft=lr, lr1=l1), comm_mb=cm, **plain)
            add(name="pc_lpft", hp=dict(lr_ft=lr, lr1=l1), comm_mb=cm, **pc)
        for m, hps in bl_grid.items():
            for hp in hps:
                r = fl3.run3(m, a.scenario, seed, hp, rounds=a.rounds, K=a.K, lr=l1); r["name"] = m; r["hp"] = dict(hp, lr1=l1); r["alpha_used"] = au; r["scenario"] = a.scenario; r["seed"] = seed; recs.append(r)
        if ctrl: recs += control(a, seed, fed, l1, lrs_loc or lrs)
    return recs

def control(a, seed, fed, l1, lrs):
    """COMPUTE-MATCHED CONTROL: the same number of rounds and epochs of body training, but with NO sharing (stage 1 purely local), then the same LP-FT.
    Any LP-FT gain over this control is attributable to federation itself."""
    au = fed.get("alpha_used"); model, kg, base = fl4.stage1(fed, "local", seed, a.rounds, a.K, lr=l1); out = []
    for lr in lrs:
        st, _ = fl4.stage2(model, kg, base, fed, "lpft", lr, seed, a.K)
        plain, _ = fl5.score_pc(model, st, fed, a.K, a.nc)
        out.append(dict(scenario=a.scenario, seed=seed, alpha_used=au, name="local_lpft", hp=dict(lr_ft=lr, lr1=l1), comm_mb=0.0, **plain))
    return out

def final_block(a, seed, lrs, l1, bl, bl_lr, lrs_loc=None, ctl=None):
    """final stage: LP-FT arms use their tuned lr1; each baseline uses ITS OWN tuned lr1"""
    recs = [r for r in seed_block(a, seed, lrs, {}, [l1], ctrl=False)]; au = recs[0]["alpha_used"]
    for m, hps in bl.items():
        for hp in hps:
            r = fl3.run3(m, a.scenario, seed, hp, rounds=a.rounds, K=a.K, lr=bl_lr[m]); r["name"] = m; r["hp"] = dict(hp, lr1=bl_lr[m]); r["alpha_used"] = au; r["scenario"] = a.scenario; r["seed"] = seed; recs.append(r)
    if ctl: recs += control(a, seed, rr.make_federation(a.scenario, a.K, seed), ctl[0], [ctl[1]])
    return recs

def best_by_val(rows):
    d = collections.defaultdict(list)
    for r in rows: d[(r["name"], json.dumps(r["hp"], sort_keys=True))].append(r["val"])
    best = {}
    for (n, h), v in d.items():
        if n not in best or np.mean(v) > best[n][0]: best[n] = (float(np.mean(v)), json.loads(h))
    return best

def extend_lr1(a, tune_f, seeds, lrs, bl):
    """Protocol rule, automated: if any method's best lr1 sits at the edge of the evaluated lr1 values, evaluate one more value beyond that edge (x/3 or x*3), at most twice."""
    for _ in range(2):
        rows = [json.loads(l) for l in open(tune_f)]; best = best_by_val(rows)
        ev = sorted({r["hp"]["lr1"] for r in rows if "lr1" in r["hp"]})
        lo = any(v[1].get("lr1") == ev[0] for v in best.values()); hi = any(v[1].get("lr1") == ev[-1] for v in best.values())
        new = round(ev[0] / 3, 5) if lo and ev[0] > 0.00101 else round(ev[-1] * 3, 5) if hi and ev[-1] < 0.0301 else None
        if new is None: break
        print(f"lr1 optimum at the edge of {ev}: also evaluating lr1={new} on the tuning seeds", flush=True)
        for s in seeds:
            if any(r["seed"] == s and r["name"] == "fedavg" and r["hp"].get("lr1") == new for r in rows): continue
            recs = seed_block(a, s, lrs, bl, [new])
            with open(tune_f, "a") as f:
                for r in recs: f.write(json.dumps(r) + "\n")
            print(f"tune seed {s} lr1={new} done", flush=True)

BOUNDS = {"lr1": (1e-4, 0.1), "lr_ft": (1e-4, 0.1), "mu": (1e-4, 1.0), "Lk_fedu": (1e-3, 1.0), "Lk_mocha": (0.5, 50.0)}   # hard limits for automatic widening

def _bkey(m, k): return f"Lk_{m}" if k == "Lk" else k

def _evaluated(rows, m, k): return sorted({r["hp"][k] for r in rows if r["name"] == m and k in r["hp"]})

def edge_requests(rows, methods):
    """(method, key, new_value) for every selected hyper-parameter (by validation) that sits at the edge of the values evaluated so far."""
    best = best_by_val(rows); out = []
    for m in methods:
        if m not in best: continue
        for k, v in best[m][1].items():
            if k == "lr1": continue                      # lr1 is handled by extend_lr1
            ev = _evaluated(rows, m, k); lo, hi = BOUNDS[_bkey(m, k)]
            if len(ev) < 2: continue
            if v == ev[0] and ev[0] / 3 >= lo: out.append((m, k, float(f"{ev[0] / 3:.3g}")))
            elif v == ev[-1] and ev[-1] * 3 <= hi: out.append((m, k, float(f"{ev[-1] * 3:.3g}")))
    return out

def ext_block(a, seed, reqs, best, rows):
    """Evaluate only the new values, at each method's currently selected lr1 (coordinate-wise widening)."""
    have = {(r["seed"], r["name"], json.dumps(r["hp"], sort_keys=True)) for r in rows}; fed = None; recs = []
    for m, k, new in reqs:
        hp0 = dict(best[m][1]); l1 = hp0.pop("lr1"); hp = dict(hp0, **{k: new}); key = (seed, m, json.dumps(dict(hp, lr1=l1), sort_keys=True))
        if key in have: continue
        if m == "lpft":
            fed = rr.make_federation(a.scenario, a.K, seed); au = fed.get("alpha_used")
            model, kg, base = fl4.stage1(fed, "avg", seed, a.rounds, a.K, lr=l1); out, _ = fl4.stage2(model, kg, base, fed, "lpft", new, seed, a.K)
            plain, pc = fl5.score_pc(model, out, fed, a.K, a.nc); cm = a.rounds * a.K * 2 * len(fl2.vec(base[0], kg["body"] + kg["bn"] + kg["head"])) * 4 / 1e6
            for nm, sc in (("lpft", plain), ("pc_lpft", pc)): recs.append(dict(scenario=a.scenario, seed=seed, alpha_used=au, name=nm, hp=dict(lr_ft=new, lr1=l1), comm_mb=cm, **sc))
        elif m == "local_lpft":
            fed = rr.make_federation(a.scenario, a.K, seed); recs += control(a, seed, fed, l1, [new])
        else:
            r = fl3.run3(m, a.scenario, seed, hp, rounds=a.rounds, K=a.K, lr=l1); r["name"] = m; r["hp"] = dict(hp, lr1=l1)
            r["alpha_used"] = next((x["alpha_used"] for x in rows if x["seed"] == seed), None); r["scenario"] = a.scenario; r["seed"] = seed; recs.append(r)
    return recs

def extend_hp(a, tune_f, seeds, methods):
    """Protocol rule, automated for lr_ft, mu, FedU Lk and MOCHA Lk (lr1 has its own routine): if the validation-selected value is at the edge of the evaluated
    values, evaluate one more value beyond it (x3 or /3) on ALL tuning seeds; repeat at most --max_ext times. Selection stays validation-only."""
    for it in range(a.max_ext):
        rows = [json.loads(l) for l in open(tune_f)]; reqs = edge_requests(rows, methods)
        if not reqs: break
        print(f"edge of grid -> extending (pass {it + 1}): {reqs}", flush=True); best = best_by_val(rows)
        for s in seeds:
            recs = ext_block(a, s, reqs, best, rows)
            with open(tune_f, "a") as f:
                for r in recs: f.write(json.dumps(r) + "\n")
            print(f"tune seed {s} ext{it + 1} done", flush=True)
    rows = [json.loads(l) for l in open(tune_f)]; left = edge_requests(rows, methods)
    if left: print(f"NOTE: still at the edge after {a.max_ext} extensions (bound or pass limit reached): {left}", flush=True)

def run_stage(a):
    tune_f = f"{a.out}_{a.dataset}_{a.scenario}_tune.jsonl"; fin_f = f"{a.out}_{a.dataset}_{a.scenario}_final.jsonl"
    fn = tune_f if a.stage == "tune" else fin_f
    seeds = [int(s) for s in (a.tune_seeds if a.stage == "tune" else a.final_seeds).split(",")]
    done = {json.loads(l)["seed"] for l in open(fn)} if os.path.exists(fn) else set()
    ctl = None
    if a.stage == "tune": lrs, bl, lr1s = fl(a.lrs), grid(a), fl(a.lr1)
    else:
        best = best_by_val([json.loads(l) for l in open(tune_f)])
        lrs = [best["lpft"][1]["lr_ft"]]; lr1s = [best["lpft"][1]["lr1"]]            # LP-FT arms share one stage 1, so one lr1
        bl = {m: [{k: v for k, v in best[m][1].items() if k != "lr1"}] for m in grid(a)}
        bl_lr = {m: best[m][1]["lr1"] for m in grid(a)}
        ctl = (best["local_lpft"][1]["lr1"], best["local_lpft"][1]["lr_ft"]) if "local_lpft" in best else None
        print("chosen on tuning validation:", {k: v[1] for k, v in best.items()}, flush=True)
        trows = [json.loads(l) for l in open(tune_f)]
        for k, v in best.items():
            for hk, val in v[1].items():
                ev = _evaluated(trows, k, hk)
                if len(ev) > 1 and val in (ev[0], ev[-1]): print(f"NOTE: {k} optimum {hk}={val} is at the edge of the evaluated values {ev}; the result is conditional on that.", flush=True)
        ta = {r.get("alpha_used") for r in map(json.loads, open(tune_f))}; print("alpha used during tuning:", ta, "(requested", a.alpha, ")", flush=True)
    need = a.n_tune if a.stage == "tune" else a.n_final; chosen = []
    for s in seeds:
        if len(chosen) >= need: break
        if s in done or not a.strict_alpha: chosen.append(s)
        elif rr.make_federation(a.scenario, a.K, s).get("alpha_used") == a.alpha: chosen.append(s)
        else: print(f"seed {s} skipped: alpha={a.alpha} is infeasible for this draw (would silently relax)", flush=True)
    if len(chosen) < need: print(f"WARNING: only {len(chosen)} of {need} seeds are feasible at alpha={a.alpha}; add more seeds to --{a.stage}_seeds", flush=True)
    for s in chosen:
        if s in done: continue
        recs = seed_block(a, s, lrs, bl, lr1s) if a.stage == "tune" else final_block(a, s, lrs, lr1s[0], bl, bl_lr, None, ctl)
        with open(fn, "a") as f:
            for r in recs: f.write(json.dumps(r) + "\n")
        print(f"{a.stage} seed {s} done", flush=True)
    if a.stage == "tune":
        extend_lr1(a, tune_f, chosen, lrs, bl); extend_hp(a, tune_f, chosen, ["lpft", "local_lpft"] + list(bl))
    if a.stage == "final": report(fin_f)

def _ci(d, conf=.95):
    d = np.asarray(d, float)
    if len(d) < 3: return None
    h = stats.t.ppf((1 + conf) / 2, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return d.mean() - h, d.mean() + h

def report_sweep(a):
    """PRIMARY analysis = first --primary_n finished seeds (pre-registered). SECONDARY = all finished seeds (declared extension, same criteria, labelled)."""
    n_all = 0
    for p in a.pools.split(","):
        fn = f"{a.sweep_prefix}_p{p}_{a.dataset}_{a.scenario}_final.jsonl"
        if os.path.exists(fn): n_all = max(n_all, len({json.loads(l)["seed"] for l in open(fn)}))
    _sweep_view(a, a.primary_n, "PRIMARY (first %d finished seeds per pool; the pre-registered analysis)" % a.primary_n)
    if n_all > a.primary_n: _sweep_view(a, None, "SECONDARY (all finished seeds per pool; extension declared before pools 2500/4700 finished; same criteria, descriptive)")

def _sweep_view(a, lim, title):
    """Client-size sweep report. One final file per pool: {prefix}_p{pool}_{dataset}_{scenario}_final.jsonl. Gain = LP-FT minus compute-matched local control (local accuracy)."""
    pools = [int(p) for p in a.pools.split(",")]; G = {}; rows = []
    for p in pools:
        fn = f"{a.sweep_prefix}_p{p}_{a.dataset}_{a.scenario}_final.jsonl"
        if not os.path.exists(fn): print(f"pool {p}: no final file yet ({fn})"); continue
        R = collections.defaultdict(dict)
        for l in open(fn):
            r = json.loads(l); R[r["name"]][r["seed"]] = r
        keep = sorted(R["lpft"])[:lim]
        def diff(m, k="acc"): return np.array([R["lpft"][s][k] - R[m][s][k] for s in keep if s in R.get(m, {})])
        G[p] = dict(gain=diff("local_lpft"), fedu=diff("fedu"), mocha=diff("mocha"), fedavg=diff("fedavg"), local=diff("local"),
                    al={R["lpft"][s].get("alpha_used") for s in keep}, sizes=None, acc=np.mean([R["lpft"][s]["acc"] for s in keep]))
    print(f"\n=== {title} ===")
    print(f"CLIENT-SIZE SWEEP  (dataset {a.dataset}, scenario {a.scenario}, requested alpha {a.alpha}; LOCAL accuracy; paired over final seeds; 95% t-interval)")
    print(f"{'pool':>6s} {'n':>3s} {'alpha':>8s} {'LP-FT acc':>10s}   {'LP-FT - local_lpft (federation gain)':>40s}   {'- FedU':>8s} {'- MOCHA':>8s} {'- Local':>8s}")
    fmt = lambda d: "n/a" if len(d) == 0 else f"{d.mean():+.3f}"
    for p in pools:
        if p not in G: continue
        g = G[p]; ci = _ci(g["gain"]); cs = f"{g['gain'].mean():+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]" if ci else f"{g['gain'].mean():+.3f} (n<3)"
        print(f"{p:6d} {len(g['gain']):3d} {str(sorted(g['al'])):>8s} {g['acc']:10.3f}   {cs:>40s}   {fmt(g['fedu']):>8s} {fmt(g['mocha']):>8s} {fmt(g['local']):>8s}")
    have = [p for p in pools if p in G]
    if len(have) < 2: print("\nneed at least the smallest and the largest pool to evaluate S1-S3"); return
    lo, hi = min(have), max(have); print(f"\nPRE-REGISTERED SWEEP CRITERIA (smallest pool {lo}, largest pool {hi})")
    c = _ci(G[lo]["gain"]); print(f"  S1 federation helps at the smallest pool (lower bound of LP-FT - local_lpft > 0): " + (f"{c[0]:+.3f} -> {'PASS' if c[0] > 0 else 'FAIL'}" if c else "need >= 3 seeds"))
    x, y = G[lo]["gain"], G[hi]["gain"]
    if len(x) >= 3 and len(y) >= 3:
        vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y); se = np.sqrt(vx + vy); df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1)) if se > 0 else len(x) + len(y) - 2
        lb = (x.mean() - y.mean()) - stats.t.ppf(.975, df) * se; print(f"  S2 gain is larger at the smallest pool than at the largest (Welch 95% lower bound of the gain difference > 0): {lb:+.3f} -> {'PASS' if lb > 0 else 'FAIL'}")
    else: print("  S2 need >= 3 seeds at both pools")
    for nm, k in (("FedU", "fedu"), ("MOCHA", "mocha")):
        c = _ci(G[lo][k]); print(f"  S3 LP-FT non-inferior to {nm} at the smallest pool (lower bound > -0.02): " + (f"{c[0]:+.3f} -> {'PASS' if c[0] > -0.02 else 'FAIL'}" if c else "need >= 3 seeds"))
    print("Failed criteria are failures. A gain that shrinks with pool size supports a regime claim only if S1 and S2 both pass.")

def run_diag(a):
    """Quick diagnostic on the FIRST tuning seed (validation numbers): does frozen BatchNorm stop the FedAvg collapse?"""
    seed = int(a.tune_seeds.split(",")[0]); g1, g2 = sorted(fl(a.lr1)), sorted(fl(a.lrs)); l1, lf = g1[len(g1) // 2], g2[len(g2) // 2]
    rows = []
    for bn in ("train", "frozen"):
        fl2.FREEZE_BN = (bn == "frozen"); fed = rr.make_federation(a.scenario, a.K, seed)
        model, kg, base = fl4.stage1(fed, "avg", seed, a.rounds, a.K, lr=l1)
        rows.append((bn, "fedavg", fl4.score(model, base, fed, a.K)))
        out, _ = fl4.stage2(model, kg, base, fed, "lpft", lf, seed, a.K); rows.append((bn, "lpft", fl5.score_pc(model, out, fed, a.K, a.nc)[0]))
        m0, kg0, b0 = fl4.stage1(fed, "avg", seed, 0, a.K); out, _ = fl4.stage2(m0, kg0, b0, fed, "lpft", lf, seed, a.K)
        rows.append((bn, "local_lpft", fl5.score_pc(m0, out, fed, a.K, a.nc)[0]))
        for m in ("fedbn", "local"):
            r = fl3.run3(m, a.scenario, seed, {}, rounds=a.rounds, K=a.K, lr=l1); rows.append((bn, m, r))
    print(f"\nDIAG seed {seed}, lr1={l1}, lr_ft={lf}, rounds={a.rounds}, alpha_used={fed.get('alpha_used')}")
    print(f"{'bn':8s}{'method':12s}{'val':>8s}{'acc':>8s}{'bal':>8s}{'worst':>8s}{'gacc':>8s}")
    for bn, m, r in rows: print(f"{bn:8s}{m:12s}{r['val']:8.3f}{r['acc']:8.3f}{r['bal']:8.3f}{r['worst']:8.3f}{r.get('gacc', float('nan')):8.3f}")
    with open(f"{a.out}_{a.dataset}_{a.scenario}_diag.jsonl", "w") as f:
        for bn, m, r in rows: f.write(json.dumps(dict(bn=bn, name=m, **{k: v for k, v in r.items() if isinstance(v, (int, float))})) + "\n")
    print("diag done", flush=True)

def report(fn):
    R = collections.defaultdict(dict)
    for l in open(fn):
        r = json.loads(l); R[r["name"]][r["seed"]] = r
    order = [m for m in ("fedavg", "fedprox", "fedu", "mocha", "fedbn", "local", "local_lpft", "lpft", "pc_lpft") if m in R]
    cols = [("acc", "local acc"), ("bal", "local bal"), ("worst", "worst"), ("gacc", "GLOBAL acc"), ("gbal", "GLOBAL bal"), ("comm_mb", "comm MB")]
    al = {sd: R["lpft"][sd].get("alpha_used") for sd in sorted(R["lpft"])}; print("alpha_used per seed:", al, "| mean tau (pc_lpft):", [round(R["pc_lpft"][s].get("mean_tau", -1), 3) for s in sorted(R["pc_lpft"])] if "pc_lpft" in R else "-")
    print(f"\n{'method':9s}" + "".join(f"{c[1]:>13s}" for c in cols) + f"   (n seeds = {len(R['lpft'])})")
    for m in order:
        row = []
        for k, _ in cols:
            v = [R[m][s][k] for s in R[m] if k in R[m][s]]; row.append(f"{np.mean(v):13.3f}" if v else f"{'-':>13s}")
        print(f"{m:9s}" + "".join(row))
    print("\npaired: method minus LP-FT  (mean diff; 95% t-interval when >= 3 seeds)")
    for m in order:
        if m == "lpft": continue
        seeds = sorted(set(R[m]) & set(R["lpft"])); cells = []
        for k in ("acc", "bal", "gacc", "gbal"):
            d = np.array([R[m][s][k] - R["lpft"][s][k] for s in seeds if k in R[m][s] and k in R["lpft"][s]])
            if len(d) == 0: cells.append(f"{'-':>26s}"); continue
            if len(d) >= 3:
                h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); cells.append(f"{k}: {d.mean():+.3f} [{d.mean()-h:+.3f},{d.mean()+h:+.3f}]")
            else: cells.append(f"{k}: {d.mean():+.3f}")
        print(f"  {m:9s} " + " | ".join(cells))
    verdict(R)

def verdict(R):
    """Pre-registered criteria on LOCAL ACCURACY (paired over final seeds, 95% t-interval; needs >= 3 seeds)."""
    S = sorted(R["lpft"])
    def lower(m, sign=1):
        d = np.array([sign * (R["lpft"][s]["acc"] - R[m][s]["acc"]) for s in S if s in R[m]])
        if len(d) < 3: return None, len(d)
        return d.mean() - stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)), len(d)
    print("\nPRE-REGISTERED CRITERIA (local accuracy, LP-FT minus method, lower 95% bound)")
    rules = [("C1 LP-FT beats the compute-matched local control (federation helps)", "local_lpft", 0.0),
             ("C2a LP-FT non-inferior to FedU (margin 0.02)", "fedu", -0.02), ("C2b LP-FT non-inferior to MOCHA (margin 0.02)", "mocha", -0.02),
             ("C3a LP-FT beats FedAvg", "fedavg", 0.0), ("C3b LP-FT beats FedProx", "fedprox", 0.0), ("C3c LP-FT beats FedBN", "fedbn", 0.0)]
    for name, m, thr in rules:
        if m not in R: print(f"  {name}: n/a"); continue
        lo, n = lower(m)
        print(f"  {name}: " + (f"lower bound {lo:+.3f} vs threshold {thr:+.2f} -> {'PASS' if lo > thr else 'FAIL'} (n={n})" if lo is not None else f"need >= 3 seeds (n={n})"))

if __name__ == "__main__":
    a = parse()
    if a.stage == "sweep": report_sweep(a); raise SystemExit(0)
    rr.setup(types.SimpleNamespace(dataset=a.dataset, scenario=a.scenario, pretrained=a.pretrained, device=a.device,
                                                img=a.img, pool=a.pool, nc=a.nc, alpha=a.alpha))
    fl2.FREEZE_BN = (a.bn == "frozen")
    run_diag(a) if a.stage == "diag" else run_stage(a)
