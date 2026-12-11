import base64, zlib, json, sys
src = "/home/claude/pgfmtl/"
files = ["fl.py", "fl2.py", "fl3.py", "fl4.py", "fl5.py", "real_run.py", "colab_run.py", "majority.py"]
payload = base64.b64encode(zlib.compress(json.dumps({f: open(src + f).read() for f in files}).encode(), 9)).decode()
payload = "\n".join(payload[i:i + 100] for i in range(0, len(payload), 100))
head = r'''# =============================================================================
# PLA real-data CLIENT-SIZE SWEEP, SECOND DATASET = OCTMNIST (v13): FedAvg -> LP-FT (+ partial prior correction) vs FedProx/FedU/MOCHA/FedBN/Local
# plus the compute-matched local control. SELF-CONTAINED single file. In Colab: Runtime -> GPU (T4), then either
#   (a) paste this whole file into ONE code cell and run it, or
#   (b) upload it and run:  !python pla_colab_single.py
# Edit the CONFIG block below. Stages are resumable (re-run after a disconnect; finished seeds are skipped and results are copied to Drive after every seed).
# =============================================================================
import os, sys, base64, zlib, json, subprocess

# ------------------------------- CONFIG --------------------------------------
DATASET, SCENARIO, NC = "octmnist", "label", 4     # second dataset: 4-class retinal OCT (97,477 training images). The first dataset was "pneumoniamnist", 2 classes.
ONLY = None      # to run one pool per session set e.g. ONLY = [1000]; later ONLY = [2500]; later ONLY = [4700]  (None = all pools in order)
MODE = "gpu"     # "gpu" = full settings on a T4 (default);  "cpu" = reduced settings, much slower per run
BN = "train"     # keep "train": frozen BatchNorm makes every method collapse to constant predictions
NFINAL = {1000: 10, 2500: 10, 4700: 5}     # final seeds per pool; pool 4700 is reduced to the primary 5-seed view (declared below)
if MODE == "cpu": NFINAL = {1000: 3, 2500: 3}
POOLS = {"gpu": [1000, 2500, 4700], "cpu": [1000, 2500]}[MODE]    # pool sizes = client sizes (pool/10 images per hospital, 80% of it used by the clients); smallest first
COMMON = {
    "gpu": ("--pretrained --device cuda --alpha 0.2 --strict_alpha --img 64 --rounds 10 --n_tune 2 "
            "--tune_seeds 100,101,102,103,104,105 --final_seeds " + ",".join(str(x) for x in range(60, 90)) + " "
            "--lr1 0.003,0.01,0.03 --lrs 0.002,0.005,0.01 --mus 0.001,0.01,0.1 --Lk_u 0.01,0.03,0.1 --Lk_m 2,5,10 --max_ext 2"),
    "cpu": ("--pretrained --device cpu --alpha 0.2 --strict_alpha --img 32 --rounds 6 --n_tune 2 "
            "--tune_seeds 100,101,102,103 --final_seeds 60,61,62,63,64,65 --lr1 0.003,0.01 --lrs 0.005,0.01 --mus 0.01,0.1 --Lk_u 0.03,0.1 --Lk_m 2,5 --max_ext 1"),
}[MODE] + f" --bn {BN} --nc {NC}"

CRITERIA = """PRE-REGISTERED REPLICATION CRITERIA v13 (second dataset: OCTMNIST, 4 classes; fixed BEFORE any OCTMNIST result exists; metric = LOCAL accuracy, paired over final seeds, 95%% t-interval)
  Every setting is identical to the PneumoniaMNIST study (v12.2) except --dataset octmnist and --nc 4: pools %s, alpha=0.2 (strict), 10 clients, EfficientNet-B0 (ImageNet), 10 rounds, same grids,
  tuning seeds 100+ (n_tune 2), final seeds 60+ (these seeds were used only on PneumoniaMNIST before). OCTMNIST was chosen AFTER the PneumoniaMNIST results were known, for a different imaging modality
  and class count, and because its 97,477-image training split makes partitions at every pool size non-overlapping across seeds. No other dataset was tried.
  S1  Federation helps at the SMALLEST pool:  lower bound of (LP-FT minus compute-matched local control 'local_lpft') > 0
  S2  The gain is larger at the smallest pool than at the largest:  Welch 95%% lower bound of (gain_smallest - gain_largest) > 0
  S3  At the smallest pool LP-FT is non-inferior to FedU and to MOCHA:  lower bound of (LP-FT minus method) > -0.02
Analysis plan (same as v12.2): PRIMARY = first 5 finished final seeds per pool (increasing seed order; infeasible-alpha seeds skipped). Pools 1000 and 2500 run up to 10 seeds (SECONDARY view, all seeds);
pool 4700 runs 5 seeds. Per-pool C1-C3 are descriptive. Hyper-parameters come from the tuning seeds' VALIDATION scores only, per pool, with automatic grid widening. Failed criteria are reported as failed.
Reporting rule: results are reported per dataset; the two datasets are NOT pooled. If S1 fails on both datasets the paper states a null result for the federated first stage; if S1 holds on only one, the paper states the claim is dataset dependent.
Majority-class baselines (global and per-client) are computed at the end for the SAME seeds, for both datasets.""" % POOLS
print(CRITERIA)
# -----------------------------------------------------------------------------

subprocess.check_call([sys.executable, "-m", "pip", "-q", "install", "medmnist", "scipy", "networkx"])
W = "/content/pla" if os.path.isdir("/content") else os.path.abspath("pla_work")
os.makedirs(W, exist_ok=True)
_B = """
'''
tail = r'''
"""
for name, text in json.loads(zlib.decompress(base64.b64decode("".join(_B.split())))).items():
    open(os.path.join(W, name), "w").write(text)
os.chdir(W); print("code unpacked in", W); open(os.path.join(W, "CRITERIA_v13.txt"), "w").write(CRITERIA)
import glob, shutil
SAVE = W
PAT = "sweep_p*.jsonl"; PAT2 = "majority_*.json"
try:
    from google.colab import drive
    drive.mount("/content/drive"); SAVE = "/content/drive/MyDrive/pla_results"; os.makedirs(SAVE, exist_ok=True)
    for f in glob.glob(SAVE + "/" + PAT) + glob.glob(SAVE + "/" + PAT2): shutil.copy(f, W)      # resume from Drive after a reset
    print("results are saved to Drive:", SAVE)
except Exception as e: print("Drive not mounted; results stay in", W, "-", e)

import torch
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
if MODE == "gpu" and not torch.cuda.is_available():
    raise SystemExit("No GPU: Runtime -> Change runtime type -> T4 GPU, then re-run.")

def save():
    if os.path.abspath(SAVE) != os.path.abspath(W):
        for f in glob.glob(PAT) + glob.glob(PAT2): shutil.copy(f, SAVE)

for pool in (ONLY or POOLS):
    for stage in ("tune", "final"):
        cmd = f"{sys.executable} colab_run.py {stage} --dataset {DATASET} --scenario {SCENARIO} --pool {pool} --n_final {NFINAL[pool]} --out sweep_p{pool} {COMMON}"
        print("\n>>>", cmd, flush=True)
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            print(line, end="", flush=True)
            if " done" in line: save()                                # save to Drive after EVERY finished seed
        if p.wait() != 0: raise SystemExit(f"stage failed: {cmd}")
        save()
    # partial sweep report after each pool (the criteria need the smallest and the largest pool)
    subprocess.run(f"{sys.executable} colab_run.py sweep --dataset {DATASET} --scenario {SCENARIO} --alpha 0.2 --pools {','.join(map(str, POOLS))} --sweep_prefix sweep --primary_n 5", shell=True)

# majority-class baselines (global and per-client) for the SAME final seeds, both datasets (the PneumoniaMNIST final files must be on Drive)
sys.path.insert(0, W)
try:
    import majority
    for ds, nc in (("octmnist", 4), ("pneumoniamnist", 2)):
        majority.run(ds, nc, POOLS, prefix="sweep", out=f"majority_{ds}.json")
    save()
except Exception as e: print("majority baseline step failed (results above are unaffected):", repr(e))

res = glob.glob(PAT) + glob.glob(PAT2); print("\nresult files:", res)
if res:
    subprocess.run(["zip", "-q", "results.zip"] + res)
    try:
        from google.colab import files; files.download("results.zip")
    except Exception as e: print("download manually:", os.path.abspath("results.zip"))
'''
out = head + payload + "\n" + tail
open(sys.argv[1], "w").write(out); print("wrote", sys.argv[1], len(out))
