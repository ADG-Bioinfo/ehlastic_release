"""Scoring peptides with the released EHLAstic coefficients.

The released model is two ensembles of 15 logistic regressions. Logistic
regression is linear, so each sub-model's probability is a sigmoid of an
affine function of the encoded peptide, and scoring needs numpy alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from typing import Iterable, Sequence

import numpy as np

from .encoding import N_FEATURES, encode, is_scorable, normalize

DEFAULT_THRESHOLD = 0.98
CHUNK_SIZE = 50_000

_ARCHIVE = "ehlastic_coefs.npz"


@dataclass(frozen=True)
class Coefficients:
    l1_coef: np.ndarray
    l1_intercept: np.ndarray
    l2_coef: np.ndarray
    l2_intercept: np.ndarray
    blosum: np.ndarray
    residues: np.ndarray
    source_sha256: str


@lru_cache(maxsize=1)
def load_coefficients() -> Coefficients:
    """Load the coefficients shipped with the package."""
    resource = files("ehlastic.data").joinpath(_ARCHIVE)
    with resource.open("rb") as handle:
        with np.load(handle, allow_pickle=False) as archive:
            fields = {key: archive[key] for key in archive.files}
    fields["source_sha256"] = str(fields["source_sha256"])
    return Coefficients(**fields)


def _ensemble_mean(features: np.ndarray, coef: np.ndarray, intercept: np.ndarray) -> np.ndarray:
    logits = features @ coef.T + intercept
    return _sigmoid(logits).mean(axis=1)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    # Branch on the sign so that neither exp() argument is large and positive,
    # which would overflow for confident predictions.
    out = np.empty_like(x)
    positive = x >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out


def score(
    peptides: Sequence[str],
    coefficients: Coefficients | None = None,
    chunk_size: int = CHUNK_SIZE,
) -> list[float | None]:
    """Score peptides.

    Returns one entry per peptide, in order, at full precision. A peptide the
    model cannot score gets ``None`` rather than a number. Peptides are
    normalized first, so a lowercase list does not score as all-NA.
    """
    if coefficients is None:
        coefficients = load_coefficients()

    normalized = [normalize(peptide) for peptide in peptides]
    results: list[float | None] = [None] * len(normalized)
    scorable = [index for index, peptide in enumerate(normalized) if is_scorable(peptide)]

    for start in range(0, len(scorable), chunk_size):
        batch = scorable[start : start + chunk_size]
        features = encode([normalized[index] for index in batch], coefficients.blosum, coefficients.residues)
        probabilities = np.maximum(
            _ensemble_mean(features, coefficients.l1_coef, coefficients.l1_intercept),
            _ensemble_mean(features, coefficients.l2_coef, coefficients.l2_intercept),
        )
        for index, probability in zip(batch, probabilities):
            results[index] = float(probability)

    return results


def predict(
    peptides: Iterable[str], threshold: float = DEFAULT_THRESHOLD
) -> list[tuple[str, float | None, bool | None]]:
    """Predict HLA-E binding for each peptide.

    Returns ``(sequence, probability, is_binder)`` per peptide, in input
    order, with the sequence normalized. Probabilities are full precision, so
    a caller can apply its own threshold. A peptide the model cannot score
    gets ``(sequence, None, None)``.
    """
    normalized = [normalize(peptide) for peptide in peptides]
    probabilities = score(normalized)
    return [
        (peptide, probability, None if probability is None else probability > threshold)
        for peptide, probability in zip(normalized, probabilities)
    ]


__all__ = [
    "CHUNK_SIZE",
    "DEFAULT_THRESHOLD",
    "Coefficients",
    "N_FEATURES",
    "load_coefficients",
    "predict",
    "score",
]
