# Partial reproduction of ESMFold: mean TM-score on CAMEO (Fig. 2B)

TRGN 599, Module 3 — Anantamurthy Rajesh

**Paper:** Lin Z, *et al.* Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science* 379, 1123 (2023). doi:10.1126/science.ade2574

**Result reproduced:** ESMFold's average TM-score on the CAMEO test set, which the paper reports as **0.83** (Fig. 2B).

## Result

| | Paper (Fig. 2B) | 10% subset | All kept targets |
|---|---|---|---|
| Targets | 194 | 14 | 141 |
| **Mean TM-score** | **0.83** | 0.886 | **0.837** |
| Median TM-score | — | 0.953 | 0.926 |
| TM-score > 0.5 | — | 14/14 | 132/141 |
| GPU | — | Tesla V100-PCIE-32GB | Tesla V100-PCIE-32GB |
| Wall time | — | 4 min 20 s | 14 min 14 s |

Per-target results (TM-score, RMSD, mean pLDDT, runtime) are in `results/`. The 10% subset scored higher only because of which 14 proteins were sampled; the full run is the number to compare. pLDDT is on a 0–1 scale.

## What was run

**The one script:** `reproduce_fig2b.py`. It selects a seeded subset of targets, folds each one with ESMFold, scores each prediction against its experimental structure with US-align, and writes a CSV plus a summary.

- **Model:** ESMFold v1 (`facebook/esmfold_v1`) through the Hugging Face `transformers` implementation (`EsmForProteinFolding.infer_pdb`), with the 3B language-model stem in fp16.
- **Scoring:** US-align (Zhang *et al.*, *Nature Methods* 2022), TM-score normalised by the length of the experimental chain.
- **Seed:** 0 (Python, NumPy, PyTorch; cuDNN deterministic). Subset selection is seeded, so `--fraction 0.1 --seed 0` always picks the same 14 targets.
- **Environment:** Python 3.10, PyTorch 2.5.1 (CUDA 12.1), transformers 4.46.3, NumPy 1.26.4, Biopython 1.88.
- **Compute:** USC CARC Discovery, `gpu` partition, one GPU.

## Data

183 CAMEO targets (PDB ID + chain) in `targets.txt`, taken from the CAMEO22 list in SimpleFold (arXiv:2509.18480, Appendix D.4), which follows EigenFold's CAMEO22 setting. `prepare_targets.py` downloads each entry from the RCSB PDB, extracts the sequence (full deposited construct) and the experimental chain, and skips chains longer than 400 residues. **141 targets were kept**; every skip and its reason is listed in `data/targets_used.tsv`.

## Deviations from the paper

1. **Checkpoint.** The paper used `esmfold_v0`, trained on PDB chains up to 2020-05-01. I used the released `esmfold_v1`, whose training cutoff is not documented. Running v0 requires the authors' `fair-esm` package with OpenFold compiled against CUDA 11.3; CARC provides only CUDA 12.x, and two build attempts failed (see `setup_env.sh`, Plan A).
2. **Implementation.** Hugging Face port instead of the authors' code (the authors' repository, facebookresearch/esm, is archived).
3. **Target set.** The paper's test set is "all 194 test proteins from April 01, 2022 through June 25, 2022" (Supplementary A.1.3), but the list is not published; the 183-target CAMEO22 list used here may differ.
4. **Length cap.** Chains over 400 residues excluded (42 of 183). The paper applied no filtering.
5. **Scoring.** US-align structural alignment; the paper does not state its exact TM-score settings.

## How to reproduce on USC CARC

```bash
# 1. Environment (Hugging Face port; no compiling). Run as a batch job, not on the login node.
sbatch --account=<ACCOUNT> --partition=gpu --gres=gpu:1 --cpus-per-task=8 --mem=32G \
       --time=2:00:00 --output=logs/build_%j.out --wrap="bash setup_env.sh B"

# 2. US-align
git clone --depth 1 https://github.com/pylelab/USalign.git usalign_src
g++ -O3 -ffast-math -o USalign usalign_src/USalign.cpp -lm

# 3. Targets (login node; limit threads to avoid OpenBLAS errors on shared nodes)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/scratch1/$USER/envs/esmfold_hf/bin/python prepare_targets.py --targets targets.txt --out data --max-len 400

# 4. Fold and score
sbatch run_repro.slurm                                   # 10% subset, seed 0
FRACTION=1.0 CHUNK=64 sbatch --gres=gpu:1 run_repro.slurm # all kept targets
```

Set `--account` in `run_repro.slurm` to your own CARC account. `CHUNK=64` lowers memory use so the job also fits a 16 GB GPU.

## Files

| File | Purpose |
|---|---|
| `reproduce_fig2b.py` | **The script that was run:** subset, fold, score, summarise |
| `run_repro.slurm` | Slurm job that runs it on one GPU |
| `prepare_targets.py` | Downloads targets from the PDB; writes sequences, native chains and the skip log |
| `setup_env.sh` | Builds the environment (`B` = Hugging Face, used; `A` = authors' code, failed on CARC) |
| `targets.txt` | The 183 CAMEO22 target IDs |
| `data/targets_used.tsv` | Which targets were kept or skipped, and why |
| `results/results_hf_v1_frac0.1_seed0.csv` | Per-target results, 10% subset |
| `results/results_hf_v1_frac1.0_seed0.csv` | Per-target results, all 141 targets |
| `logs/` | Slurm logs for the environment builds and both runs |

**Not used in the final run** (kept as a record of the failed Plan A): `environment.yml`, `run_fold.slurm`, `fold.py`, `score_tm.py`.

Downloaded structures (`data/cif/`, `data/native/`), predicted PDB files (`results/pdb/`) and the US-align build are excluded from the repository (see `.gitignore`); the scripts above regenerate them.

## AI use

Scripts were written with help from Claude (Anthropic). All commands were run and all results produced by me on CARC. The full prompt log is in the report's appendix.
