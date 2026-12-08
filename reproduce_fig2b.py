"""Partial reproduction of Lin et al., Science 2023, Fig. 2B:
ESMFold mean TM-score on CAMEO (paper: 0.83).

One script: pick a seeded subset of targets -> fold with esmfold_v0 -> TM-score vs native.

    python reproduce_fig2b.py --fraction 0.1      # first run: 10% subset
    python reproduce_fig2b.py --fraction 1.0      # everything in data/targets.fasta

Inputs (made by prepare_targets.py on the login node):
    data/targets.fasta, data/native/<id>.pdb
Needs: ./USalign (compiled from US-align source).

Backends:
  --backend esm_v0  authors' fair-esm package, esmfold_v0 (the paper's model; needs OpenFold build)
  --backend hf_v1   Hugging Face port, facebook/esmfold_v1 (no compiling; NOT the paper's checkpoint)

APIs used, and where they are defined:
    esm.pretrained.esmfold_v0()                -> esm/pretrained.py ("This version was used for the paper")
    model.infer_pdb / model.set_chunk_size     -> authors' README ESMFold example
    EsmForProteinFolding.infer_pdb             -> transformers/models/esm/modeling_esmfold.py
    EsmFoldingTrunk.set_chunk_size (model.trunk) -> same file
If any raise AttributeError, check those files in your installed package version.
"""
import argparse
import csv
import os
import random
import statistics
import subprocess
import time

import numpy as np
import torch

PAPER_TM_CAMEO = 0.83


def fix_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def read_fasta(path):
    records, name, seq = [], None, []
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            if name:
                records.append((name, "".join(seq)))
            name, seq = line[1:].split()[0], []
        elif line:
            seq.append(line)
    if name:
        records.append((name, "".join(seq)))
    return records


def pick_subset(records, fraction, seed):
    """Seeded random subset; sorted by name so the order is reproducible too."""
    n = max(1, round(len(records) * fraction))
    rng = random.Random(seed)
    return sorted(rng.sample(records, n))


def load_model(backend, chunk_size):
    if backend == "esm_v0":
        import esm
        model = esm.pretrained.esmfold_v0().eval().cuda()
        if chunk_size:
            model.set_chunk_size(chunk_size)
    elif backend == "hf_v1":
        from transformers import EsmForProteinFolding
        model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1")
        model.esm = model.esm.half()  # 3B language-model stem in fp16 so it fits a 16 GB GPU
        model = model.eval().cuda()
        if chunk_size:
            model.trunk.set_chunk_size(chunk_size)
    else:
        raise ValueError(backend)
    return model


def mean_plddt(pdb_text):
    # ESMFold writes per-residue pLDDT into the B-factor column.
    vals = [float(l[60:66]) for l in pdb_text.splitlines()
            if l.startswith("ATOM") and l[12:16].strip() == "CA"]
    return sum(vals) / len(vals) if vals else float("nan")


def tm_score(usalign, pred, native):
    """TM-score normalised by the native (structure 2 = US-align default -a 0)."""
    out = subprocess.run([usalign, pred, native, "-outfmt", "2"],
                         capture_output=True, text=True, check=True).stdout
    lines = [l for l in out.splitlines() if l.strip()]
    row = dict(zip(lines[0].lstrip("#").split("\t"), lines[1].split("\t")))
    return float(row["TM2"]), float(row["RMSD"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", default="data/targets.fasta")
    ap.add_argument("--natives", default="data/native")
    ap.add_argument("--usalign", default="./USalign")
    ap.add_argument("--backend", default="esm_v0", choices=["esm_v0", "hf_v1"])
    ap.add_argument("--fraction", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk-size", type=int, default=None, help="e.g. 64 on 16 GB GPUs")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    fix_seeds(args.seed)
    os.makedirs(os.path.join(args.out, "pdb"), exist_ok=True)

    all_targets = read_fasta(args.fasta)
    subset = pick_subset(all_targets, args.fraction, args.seed)
    print(f"{len(subset)}/{len(all_targets)} targets (fraction={args.fraction}, seed={args.seed})")

    model = load_model(args.backend, args.chunk_size)
    print(f"backend={args.backend} gpu={torch.cuda.get_device_name(0)} torch={torch.__version__}")

    rows = []
    for name, seq in subset:
        t0 = time.time()
        pred = os.path.join(args.out, "pdb", f"{name}.pdb")
        try:
            with torch.no_grad():
                pdb = model.infer_pdb(seq)
            open(pred, "w").write(pdb)
            tm, rmsd = tm_score(args.usalign, pred, os.path.join(args.natives, f"{name}.pdb"))
            rows.append([name, len(seq), round(tm, 4), round(rmsd, 2),
                         round(mean_plddt(pdb), 2), round(time.time() - t0, 1), "ok"])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            rows.append([name, len(seq), "", "", "", round(time.time() - t0, 1), "OOM"])
        print(rows[-1], flush=True)

    tag = f"{args.backend}_frac{args.fraction}_seed{args.seed}"
    with open(os.path.join(args.out, f"results_{tag}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target", "length", "tm_score", "rmsd", "mean_plddt", "seconds", "status"])
        w.writerows(rows)

    tms = [r[2] for r in rows if r[-1] == "ok"]
    if tms:
        print(f"\nn = {len(tms)} folded ({len(rows) - len(tms)} OOM)")
        print(f"mean TM-score   = {statistics.mean(tms):.3f}   (paper Fig. 2B, CAMEO: {PAPER_TM_CAMEO})")
        print(f"median TM-score = {statistics.median(tms):.3f}")
        print(f"TM > 0.5        = {sum(t > 0.5 for t in tms)}/{len(tms)}")


if __name__ == "__main__":
    main()
