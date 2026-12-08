"""Download CAMEO target structures from the PDB and write sequences + native chains.

Run on the CARC LOGIN node (needs internet):
    python prepare_targets.py --targets targets.txt --out data --max-len 400

targets.txt: one target per line, "PDBID-CHAIN" (e.g. 7dz2-C). Lines starting with # are ignored.
Outputs:
    data/targets.fasta          sequences to fold (full deposited construct, from _entity_poly)
    data/native/<id>.pdb        the single native chain, for TM-score
    data/targets_used.tsv       what was kept / skipped and why  (put this in your report)
"""
import argparse
import os
import urllib.request

from Bio.PDB import MMCIFParser, PDBIO, Select
from Bio.PDB.MMCIF2Dict import MMCIF2Dict


class ChainSelect(Select):
    def __init__(self, chain_id):
        self.chain_id = chain_id

    def accept_chain(self, chain):
        return chain.id == self.chain_id

    def accept_residue(self, residue):
        return residue.id[0] == " "  # standard residues only, drop waters/ligands


def as_list(x):
    return x if isinstance(x, list) else [x]


def entity_sequence(cif_dict, chain_id):
    """Canonical one-letter sequence of the entity whose author chain list contains chain_id."""
    strands = as_list(cif_dict["_entity_poly.pdbx_strand_id"])
    seqs = as_list(cif_dict["_entity_poly.pdbx_seq_one_letter_code_can"])
    for strand_list, seq in zip(strands, seqs):
        if chain_id in [s.strip() for s in strand_list.split(",")]:
            return seq.replace("\n", "").replace(" ", "")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument("--max-len", type=int, default=400,
                    help="skip longer chains (GPU memory); report this as a deviation")
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out, "cif"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "native"), exist_ok=True)
    parser = MMCIFParser(QUIET=True)
    fasta, log = [], ["target\tstatus\tlength"]

    for line in open(args.targets):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        pdb_id, chain = line.split("-")
        tid = f"{pdb_id.lower()}-{chain}"
        cif_path = os.path.join(args.out, "cif", f"{pdb_id.lower()}.cif")
        try:
            if not os.path.exists(cif_path):
                urllib.request.urlretrieve(
                    f"https://files.rcsb.org/download/{pdb_id.upper()}.cif", cif_path)
            seq = entity_sequence(MMCIF2Dict(cif_path), chain)
            if seq is None:
                log.append(f"{tid}\tskipped: chain not found\t-")
                continue
            if len(seq) > args.max_len:
                log.append(f"{tid}\tskipped: longer than {args.max_len}\t{len(seq)}")
                continue
            structure = parser.get_structure(tid, cif_path)
            io = PDBIO()
            io.set_structure(structure[0])
            io.save(os.path.join(args.out, "native", f"{tid}.pdb"), ChainSelect(chain))
            fasta.append(f">{tid}\n{seq}")
            log.append(f"{tid}\tkept\t{len(seq)}")
        except Exception as e:  # keep going; every skip is logged
            log.append(f"{tid}\tskipped: {type(e).__name__}: {e}\t-")

    with open(os.path.join(args.out, "targets.fasta"), "w") as f:
        f.write("\n".join(fasta) + "\n")
    with open(os.path.join(args.out, "targets_used.tsv"), "w") as f:
        f.write("\n".join(log) + "\n")
    print("\n".join(log))
    print(f"\nKept {len(fasta)} targets -> {args.out}/targets.fasta")


if __name__ == "__main__":
    main()
