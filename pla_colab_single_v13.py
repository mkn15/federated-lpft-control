# =============================================================================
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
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
BsuZ75Ls9+sg+yYGWsY0i9vFhUXu3zg1oZaU7kAsH6rTxFxN6KzYAPX/WPkTT8A/RwD15J8lgGr9qwug8N8u/tvDf4/x3xP89w3+
+9u9BVOPdxqPW43Hu43He43HjxuPnzQef9N4/LfG428bj7/btK1Jzx7aOy9H0nOnu2Jv67tS58OeW81qgNUcskCcxor4E60zq0wB
qML2FcK0aJdsTtDsAFcntGwVOwHqhCer+nFNl4XFVMmRCo6o4KjbjemyVa64J1X4115dPbhklOu1bL2WXQQ0nzmMIGOYZtQ6fv6M
Xu8Ubz3xcJt3qfmUQv2sj85769IodNxmEPs11Wb5arsNgu0mGJNYQJerOiCTyTIVWn+9miOhOoyKJTUcqtD8FxeimHsXiBkG8IMx
yeUeNR6P9jZhSbiZL696SR3A1mKv8pndaewCeeFg7ezU4npecsaCM1/fXH86XzGMMEn03CdrFa4C2Mxcsuq2tNKRfB+Gym+QBWgI
9d8QxqBhKP7qMZdE1kphyeu8PigvvraUxOkUiVGcJWlXKfvLKLO2ycuixM7mxFbmXmda2LHKKBy3AmulTPOY8fHoEZFb1ml0kjE8
tqioDTOtoRQltGtZwxLdUhjJ3n0/N8deodr1zYnHQumLm9wi0cZqbDkWYU/6zSz/Y3Elzm8yhTTzEpJ8DPuZY1nKMFU9rhKfWiKX
SxEkaWjipgxXy6kKl3KOZstls2hz5wvFRK1QjDgCFcVaUY4x9/UV6gYQOFAAUPjgwfkn2fOCs1WlqtxzmMqa7NBrXZrx2NuphDrh
PDfGOqHUcoNnXCbkk3kyhVYrytsmG27MhCUF8V6IyKk8HeJHeDztcCYKGW2bqcGbfp5d5vtiYC6JaLBzks8AAA4ui/pvH2xQ9SzY
+zcyttc/Nvz07cjO+VCsij3LHeyAcWvL5FlZ4I4W59vIIrbOuNCyZjWRXTCTYgAWDa0CWCsIBMTVr+fvQV2glCw4TxYphR1VePA2
1HWc0ULqXQtlL2kwERXTQI3ynoXlGCZydKoWRX1Ea9tzPoP3aXJYWElREWnMfD3IFXp8W1Z1SSh+XyF3MaWcL+f2DkGFwNvZKljf
fbZi5qZfi3Y1/bW+z/gaeeuGY77Gtjx/5SMHLfNO5sRhiksY/pxWjcv5NEOC6pbacphPzA2XaZXfpWLSjS3kDcyfvn398y/vD7df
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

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
