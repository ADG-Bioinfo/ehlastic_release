"""Extract the released EHLAstic model into a numpy archive.

Maintainer tool. It needs scikit-learn and joblib, which the installed
package does not. Run it once; commit its output.

The released model is two ensembles of 15 LogisticRegression estimators.
Logistic regression keeps only `coef_` and `intercept_`, so the package can
score peptides with numpy alone and needs neither a pickle nor scikit-learn.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import joblib
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_JOBLIB = REPO / "data" / "EHLAstic_Coefs" / "ehlastic_final.joblib"
DEFAULT_BLOSUM = (
    REPO
    / "data"
    / "ProteinAlignment-GapPenaltyTraceback-BLOSUM62Matrix"
    / "BLOSUM62.txt"
)
DEFAULT_OUT = REPO / "src" / "ehlastic" / "data" / "ehlastic_coefs.npz"

N_SUB_MODELS = 15
N_FEATURES = 216


def stack_ensemble(ensemble, name):
    if len(ensemble) != N_SUB_MODELS:
        raise ValueError(f"{name}: expected {N_SUB_MODELS} sub-models, got {len(ensemble)}")
    for i, model in enumerate(ensemble):
        if model.coef_.shape != (1, N_FEATURES):
            raise ValueError(f"{name}[{i}]: coef_ shape {model.coef_.shape}")
        # predict_proba[:, 1] is the binder probability only while the positive
        # class sits at index 1. A reordered pickle would invert every score.
        if not np.array_equal(model.classes_, np.array([0.0, 1.0])):
            raise ValueError(f"{name}[{i}]: classes_ is {model.classes_}, expected [0. 1.]")
    coef = np.vstack([m.coef_[0] for m in ensemble]).astype(np.float64)
    intercept = np.array([m.intercept_[0] for m in ensemble], dtype=np.float64)
    return coef, intercept


def read_blosum(path):
    with open(path, newline="") as handle:
        rows = list(csv.reader(handle))
    header = rows[0]
    if header[0] != "amino.acid":
        raise ValueError(f"{path}: first column is {header[0]!r}, expected 'amino.acid'")
    residues = np.array(header[1:], dtype="<U1")
    matrix = np.array([[float(v) for v in row[1:]] for row in rows[1:]], dtype=np.float64)
    row_residues = [row[0] for row in rows[1:]]
    if row_residues != list(residues):
        raise ValueError(f"{path}: row order {row_residues} does not match column order")
    return matrix, residues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joblib", type=Path, default=DEFAULT_JOBLIB)
    parser.add_argument("--blosum", type=Path, default=DEFAULT_BLOSUM)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    l1, l2 = joblib.load(args.joblib)
    l1_coef, l1_intercept = stack_ensemble(l1, "l1")
    l2_coef, l2_intercept = stack_ensemble(l2, "l2")
    blosum, residues = read_blosum(args.blosum)

    source_sha256 = hashlib.sha256(args.joblib.read_bytes()).hexdigest()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        l1_coef=l1_coef,
        l1_intercept=l1_intercept,
        l2_coef=l2_coef,
        l2_intercept=l2_intercept,
        blosum=blosum,
        residues=residues,
        source_sha256=np.array(source_sha256),
    )

    print(f"l1_coef {l1_coef.shape}")
    print(f"l1_intercept {l1_intercept.shape}")
    print(f"l2_coef {l2_coef.shape}")
    print(f"l2_intercept {l2_intercept.shape}")
    print(f"blosum {blosum.shape}")
    print(f"residues {residues.shape} {''.join(residues)}")
    print(f"source_sha256 {source_sha256}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
