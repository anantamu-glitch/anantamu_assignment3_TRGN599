"""TM-score of each prediction against its native chain, using US-align.

    python score_tm.py --preds preds --natives data/native --usalign ./USalign

TM-score is normalised by the NATIVE (reference) length: native is passed as structure 2,
and US-align's default (-a 0 / "TM2") normalises by structure 2.
Writes results.csv and prints the mean to put beside the paper's 0.83.
"""
import argparse
import csv
import glob
import os
import statistics
import subprocess


def tm_score(usalign, pred, native):
    out = subprocess.run([usalign, pred, native, "-outfmt", "2"],
                         capture_output=True, text=True, check=True).stdout
    lines = [l for l in out.splitlines() if l.strip()]
    header = lines[0].lstrip("#").split("\t")
    values = lines[1].split("\t")
    row = dict(zip(header, values))
    return float(row["TM2"]), float(row["RMSD"]), int(row["L2"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="preds")
    ap.add_argument("--natives", default="data/native")
    ap.add_argument("--usalign", default="./USalign")
    ap.add_argument("--out", default="results.csv")
    args = ap.parse_args()

    rows = []
    for pred in sorted(glob.glob(os.path.join(args.preds, "*.pdb"))):
        name = os.path.basename(pred)[:-4]
        native = os.path.join(args.natives, f"{name}.pdb")
        if not os.path.exists(native):
            continue
        tm, rmsd, l_native = tm_score(args.usalign, pred, native)
        rows.append((name, l_native, tm, rmsd))

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target", "native_resolved_len", "tm_score", "rmsd"])
        w.writerows(rows)

    tms = [r[2] for r in rows]
    print(f"n = {len(tms)} targets")
    print(f"mean TM-score   = {statistics.mean(tms):.3f}   (paper, CAMEO: 0.83)")
    print(f"median TM-score = {statistics.median(tms):.3f}")
    print(f"TM > 0.5        = {sum(t > 0.5 for t in tms)}/{len(tms)}")


if __name__ == "__main__":
    main()
