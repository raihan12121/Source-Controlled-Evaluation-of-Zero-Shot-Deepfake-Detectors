"""E3 ablation ladder driver: train and evaluate ladder variants one after another (GPU), resumable.

Variants (each adds ONE thing to the previous one; all share the GenD-style base recipe):
  A0  unpaired base               paired_frac 0,   recon_frac 0,   no erasure
  A1  + same-source pairing        paired_frac 0.5
  A2  + reconstruction negatives   recon_frac 0.2
  A3  + identity erasure           eraser on, nuisance [identity],                          global (not class-conditional)
  A4  + compression/resolution     nuisance [identity, compression, resolution],             global
  A5  + class-conditional          same nuisance, class-conditional centering (the full method)

For every variant: python scripts/train.py ... (skipped if train_log.json exists; train.py itself resumes from last.pt),
then python scripts/08_evaluate_all.py on the key sets (skipped for sets whose result file already exists).

  python scripts/30_run_ladder.py --variants A0 A1 --model ViT-B-16 --seed 0 --out outputs/E3_pilot
"""
import argparse
import json
import os
import subprocess
import sys

KEY_SETS = ["ffpp_test", "ffpp_faceshifter", "celebdf", "dfdcp", "dfdc", "wild", "aligned_224", "aligned_512"]
NOERASE = ["model.use_eraser=false", "erasure.enabled=false"]
ERASE = ["model.use_eraser=true", "erasure.enabled=true"]
VARIANTS = {
    "A0": NOERASE + ["data.paired_frac=0.0", "data.recon_frac=0.0"],
    "A1": NOERASE + ["data.paired_frac=0.5", "data.recon_frac=0.0"],
    "A2": NOERASE + ["data.paired_frac=0.5", "data.recon_frac=0.2"],
    "A3": ERASE + ["data.paired_frac=0.5", "data.recon_frac=0.2", "erasure.nuisance=[identity]", "erasure.class_conditional=false"],
    "A4": ERASE + ["data.paired_frac=0.5", "data.recon_frac=0.2", "erasure.nuisance=[identity,compression,resolution]",
                   "erasure.class_conditional=false"],
    "A5": ERASE + ["data.paired_frac=0.5", "data.recon_frac=0.2", "erasure.nuisance=[identity,compression,resolution]",
                   "erasure.class_conditional=true"],
    # WP3: reconstruction negatives with their high frequencies replaced by those of the real frame (frequency-matched)
    "A2F": NOERASE + ["data.paired_frac=0.5", "data.recon_frac=0.2", "data.aug.recon_hf_swap=true", "data.aug.recon_hf_cutoff=0.25"],
    # WP4: source-invariance penalty (logit decorrelated from low-level source statistics given the label)
    "A1S": NOERASE + ["data.paired_frac=0.5", "data.recon_frac=0.0", "leak.enabled=true", "leak.lambda=1.0"],
    "A2S": NOERASE + ["data.paired_frac=0.5", "data.recon_frac=0.2", "leak.enabled=true", "leak.lambda=1.0"],
    "A2FS": NOERASE + ["data.paired_frac=0.5", "data.recon_frac=0.2", "data.aug.recon_hf_swap=true",
                       "data.aug.recon_hf_cutoff=0.25", "leak.enabled=true", "leak.lambda=1.0"],
    # E5 controls (all share A3's recipe unless stated)
    "C1": ERASE + ["data.paired_frac=0.5", "data.recon_frac=0.2", "erasure.nuisance=[identity]", "erasure.class_conditional=false",
                   "erasure.control=random"],      # erase a random concept of the same size
    "C2": ERASE + ["data.paired_frac=0.5", "data.recon_frac=0.2", "erasure.nuisance=[identity]", "erasure.class_conditional=false",
                   "erasure.control=shuffled"],    # identity values assigned to the wrong samples
    "C3": ERASE + ["data.paired_frac=0.5", "data.recon_frac=0.0", "erasure.nuisance=[identity]", "erasure.class_conditional=false"],
                                                   # erasure only (no reconstruction negatives)
}


def run(cmd, log):
    print(" ".join(cmd), flush=True)
    with open(log, "a") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", required=True, choices=list(VARIANTS))
    ap.add_argument("--model", default="ViT-B-16")
    ap.add_argument("--pretrained", default="openai", help="open_clip tag (e.g. laion2b_s34b_b88k); ignored for timm: models")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/E3_pilot")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--steps", type=int, default=200)
    a = ap.parse_args()
    py = sys.executable
    for v in a.variants:
        out = f"{a.out}/{v}/seed{a.seed}"
        os.makedirs(out, exist_ok=True)
        log = f"{out}/run.log"
        if not os.path.exists(f"{out}/train_log.json"):
            sets = ["--set", f"model.name={a.model}", f"model.pretrained={a.pretrained}", f"train.seed={a.seed}", f"train.epochs={a.epochs}",
                    f"train.steps_per_epoch={a.steps}", "train.workers=4", "train.val_videos=200"] + VARIANTS[v]
            rc = run([py, "scripts/train.py", "--config", "configs/base.yaml", "--out", out, "--set"] + sets[1:], log)
            if rc != 0 or not os.path.exists(f"{out}/train_log.json"):
                print(f"{v}: training did not finish (exit code {rc}); see {log}", flush=True)
                sys.exit(rc or 3)
        todo = [s for s in KEY_SETS if not os.path.exists(f"{out}/eval/{s}.json")]
        if todo:
            rc = run([py, "scripts/08_evaluate_all.py", "--ckpt", f"{out}/best.pt", "--sets"] + todo, log)
            if rc != 0:
                print(f"{v}: evaluation failed (exit code {rc}); see {log}", flush=True)
                sys.exit(rc)
        res = {s: json.load(open(f"{out}/eval/{s}.json")) for s in KEY_SETS}
        tl = json.load(open(f"{out}/train_log.json"))
        print(f"== {v} done | FF++ val {tl['full_val_video_auroc']:.4f} | " +
              " ".join(f"{s}={res[s]['video_auroc']:.3f}" for s in KEY_SETS), flush=True)


if __name__ == "__main__":
    main()
