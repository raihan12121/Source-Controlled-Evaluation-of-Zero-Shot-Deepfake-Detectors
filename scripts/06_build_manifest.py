"""Phase P1 / Step 7a: build the final manifests, validate them and check leakage.

Writes data/manifests/
  train_val.csv                 FF++ train+val crops + SD-1.5 reconstruction negatives (train)   [used by train.py]
  eval_<name>.csv               one manifest per zero-shot / test set (all rows split == 'test')
  manifests_report.json         counts and every check result
Exit code 1 if any hard check fails (so training can refuse to start on a bad build).

Checks: required columns / label values / categories / duplicate paths / mixed-label videos (per manifest); every file
exists; FF++ video/source ids never span train, val and test; near-duplicate images (perceptual hash) between a
sample of TRAIN crops and a sample of every evaluation set.

  python scripts/06_build_manifest.py [--skip_phash]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from saneclip.data.manifest import check_leakage, validate  # noqa: E402

P = "data/processed"
DF40_METHODS = ["CollabDiff", "MidJourney", "whichfaceisreal", "styleclip", "deepfacelab", "heygen", "sd2.1", "DiT",
                "pixart", "StyleGANXL", "simswap", "sadtalker",
                "SiT", "StyleGAN3", "e4e", "blendface", "facedancer", "fsgan", "inswap", "uniface", "fomm", "lia", "tpsm", "wav2lip"]


def rd(p):
    return pd.read_csv(p, dtype={"video_id": str, "source_video_id": str})


def summarize(df):
    v = df.drop_duplicates("video_id")
    return {"rows": int(len(df)), "videos": int(len(v)), "real_rows": int((df.label == 0).sum()),
            "fake_rows": int((df.label == 1).sum()), "real_videos": int((v.label == 0).sum()),
            "fake_videos": int((v.label == 1).sum()), "splits": sorted(df.split.unique().tolist())}


def phash_bits(paths):
    import imagehash
    from PIL import Image
    out = []
    for p in paths:
        with Image.open(p) as im:
            out.append(int(str(imagehash.phash(im.convert("RGB"))), 16))
    return np.array(out, dtype=np.uint64)


def hamming_min(a, b):
    """For each element of a, the minimum Hamming distance to any element of b."""
    pop = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    best = np.full(len(a), 64, dtype=np.int32)
    for j in range(0, len(b), 500):
        x = (a[:, None] ^ b[None, j:j + 500]).view(np.uint8).reshape(len(a), -1, 8)
        best = np.minimum(best, pop[x].sum(2).min(1))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip_phash", action="store_true")
    ap.add_argument("--phash_n", type=int, default=3000)
    a = ap.parse_args()
    os.makedirs("data/manifests", exist_ok=True)
    errors, report = [], {}

    ffpp = rd(f"{P}/ffpp/manifest_part.csv")
    recon = rd(f"{P}/ffpp_recon/manifest_part.csv")
    train_val = pd.concat([ffpp[ffpp.split.isin(["train", "val"])], recon[recon.split == "train"]], ignore_index=True)

    evals = {
        "ffpp_test": ffpp[(ffpp.split == "test") & (ffpp.method != "FaceShifter")],
        "ffpp_faceshifter": ffpp[(ffpp.split == "test") & ((ffpp.method == "FaceShifter") | (ffpp.label == 0))].assign(dataset="ffpp_faceshifter"),
        "celebdf": rd(f"{P}/celebdf/manifest_part.csv"),
        "dfdc": rd(f"{P}/dfdc/manifest_part.csv"),
        "dfd": rd(f"{P}/dfd/manifest_part.csv"),
        "dfdcp": rd(f"{P}/dfdcp/manifest_part.csv"),
        "wild": rd(f"{P}/wild/manifest_part.csv"),
        "aligned_224": rd(f"{P}/aligned/manifest_224.csv"),
        "aligned_512": rd(f"{P}/aligned/manifest_512.csv"),
    }
    for m in DF40_METHODS:
        evals[f"df40_{m}"] = rd(f"{P}/df40/{m}/manifest_part.csv")
        evals[f"df40m_{m}"] = rd(f"{P}/df40m/{m}/manifest_part.csv")

    sets = {"train_val": train_val, **{f"eval_{k}": v for k, v in evals.items()}}
    for name, df in sets.items():
        errs = validate(df)
        miss = int((~df.path.map(os.path.exists)).sum())
        if miss:
            errs.append(f"{miss} files missing")
        if name != "train_val" and set(df.split.unique()) != {"test"}:
            errs.append("eval manifest has non-test rows")
        errors += [f"{name}: {e}" for e in errs]
        report[name] = {**summarize(df), "errors": errs}
        df.to_csv(f"data/manifests/{name}.csv", index=False)
    # videos of the training manifest must only be real videos with face crops; check pairing coverage
    tv = train_val[train_val.split == "train"]
    real_src = set(tv[tv.label == 0].source_video_id)
    fake_src = set(tv[(tv.label == 1) & (tv.category != "recon")].source_video_id)
    recon_src = set(tv[tv.category == "recon"].source_video_id)
    report["train_pairing"] = {"sources_with_real": len(real_src), "sources_with_manipulated_fake": len(fake_src & real_src),
                               "sources_with_recon": len(recon_src & real_src), "fake_sources_without_real": len(fake_src - real_src)}

    # FF++ leakage across ALL splits (train/val/test) - ids must never span splits
    leaks = check_leakage(ffpp)
    report["ffpp_leakage"] = leaks
    errors += [f"ffpp leakage: {l}" for l in leaks]

    if not a.skip_phash:
        rng = np.random.default_rng(0)
        tr_paths = train_val[train_val.split == "train"].path.to_numpy()
        tr = phash_bits(rng.choice(tr_paths, min(a.phash_n, len(tr_paths)), replace=False))
        report["phash_vs_train"] = {}
        for name, df in evals.items():
            ev = phash_bits(rng.choice(df.path.to_numpy(), min(400, len(df)), replace=False))
            d = hamming_min(ev, tr)
            near = int((d <= 4).sum())
            same = int((d <= 2).sum())  # <=2 bits = effectively the same image; 3-4 bits is usually just a similar composition
            report["phash_vs_train"][name] = {"checked": int(len(ev)), "near_duplicates(<=4 bits)": near,
                                               "identical(<=2 bits)": same, "min_distance": int(d.min())}
            if same and not name.startswith("ffpp_test"):
                errors.append(f"{name}: {same} eval crops are (near-)identical to training crops")
    report["errors"] = errors
    json.dump(report, open("data/manifests/manifests_report.json", "w"), indent=1)
    for k, v in report.items():
        if isinstance(v, dict) and "rows" in v:
            print(f"{k:28s} rows={v['rows']:7d} videos={v['videos']:6d} real/fake rows={v['real_rows']}/{v['fake_rows']} errors={v['errors'] or 'none'}")
    print("train pairing:", report["train_pairing"])
    if "phash_vs_train" in report:
        print("phash near-duplicates vs train:", {k: v["near_duplicates(<=4 bits)"] for k, v in report["phash_vs_train"].items() if v["near_duplicates(<=4 bits)"]} or "none")
    print("ERRORS:", errors or "none")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
