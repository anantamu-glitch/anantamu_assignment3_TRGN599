"""Fold every sequence in a FASTA with ESMFold and record pLDDT + runtime.

    python fold.py --fasta data/targets.fasta --out preds --model v0      # Plan A (paper model)
    python fold.py --fasta data/targets.fasta --out preds --model hf_v1   # Plan B (HF port)

The authors' esm-fold CLI always loads esmfold_v1, so this script calls the loader directly.
"""
import argparse
import csv
import os
import random
import time

import numpy as np
import torch


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def load_model(which):
    if which in ("v0", "v1"):
        import esm
        model = esm.pretrained.esmfold_v0() if which == "v0" else esm.pretrained.esmfold_v1()
    elif which == "hf_v1":
        # VERIFY in the transformers docs: EsmForProteinFolding and its infer_pdb method.
        from transformers import EsmForProteinFolding
        model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1")
    else:
        raise ValueError(which)
    return model.eval().cuda()


def mean_plddt(pdb_text):
    # ESMFold writes per-residue pLDDT into the B-factor column of CA atoms.
    vals = [float(l[60:66]) for l in pdb_text.splitlines()
            if l.startswith("ATOM") and l[12:16].strip() == "CA"]
    return sum(vals) / len(vals) if vals else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--out", default="preds")
    ap.add_argument("--model", default="v0", choices=["v0", "v1", "hf_v1"])
    ap.add_argument("--chunk-size", type=int, default=None,
                    help="lower GPU memory at the cost of speed (e.g. 128, 64, 32)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seeds(args.seed)
    os.makedirs(args.out, exist_ok=True)
    model = load_model(args.model)
    if args.chunk_size:
        model.set_chunk_size(args.chunk_size)  # in authors' README; VERIFY for the HF port
    print(f"model={args.model} gpu={torch.cuda.get_device_name(0)} torch={torch.__version__}")

    rows = []
    for name, seq in read_fasta(args.fasta):
        t0 = time.time()
        try:
            with torch.no_grad():
                pdb = model.infer_pdb(seq)
            with open(os.path.join(args.out, f"{name}.pdb"), "w") as f:
                f.write(pdb)
            rows.append([name, len(seq), f"{mean_plddt(pdb):.2f}", f"{time.time() - t0:.1f}", "ok"])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            rows.append([name, len(seq), "", f"{time.time() - t0:.1f}", "OOM"])
        print(rows[-1], flush=True)

    with open(os.path.join(args.out, "fold_log.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target", "length", "mean_plddt", "seconds", "status"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
