"""Peptide normalization, validation and BLOSUM62 encoding."""

from __future__ import annotations

from typing import Sequence

import numpy as np

PEPTIDE_LENGTH = 9
BLOSUM_COLUMNS = 24
N_FEATURES = PEPTIDE_LENGTH * BLOSUM_COLUMNS

STANDARD_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")

_BYTE_ORDER_MARK = "\ufeff"


def normalize(peptide: str) -> str:
    """Return the peptide as the model sees it.

    Strips a leading byte order mark, which Excel and Notepad write on the
    first line of a UTF-8 file, then surrounding whitespace, which includes
    the carriage return of a CRLF line ending. A peptide that keeps either
    would be the wrong length and would silently score as NA.
    """
    return peptide.lstrip(_BYTE_ORDER_MARK).strip().upper()


def is_scorable(peptide: str) -> bool:
    """Whether the model can score this already-normalized peptide.

    The model takes 9-mers of standard amino acids. BLOSUM62 can encode the
    ambiguity codes B, Z and X and the stop character *, but the model never
    saw them, so a score for them would be a number nobody can act on.
    """
    return len(peptide) == PEPTIDE_LENGTH and set(peptide) <= STANDARD_AMINO_ACIDS


def encode(
    peptides: Sequence[str], blosum: np.ndarray, residues: np.ndarray
) -> np.ndarray:
    """Encode scorable peptides as concatenated BLOSUM62 rows.

    Returns an array of shape ``(len(peptides), N_FEATURES)``. Every peptide
    must satisfy :func:`is_scorable`.
    """
    if len(peptides) == 0:
        return np.empty((0, N_FEATURES), dtype=np.float64)

    row_of = {residue: index for index, residue in enumerate(map(str, residues))}
    indices = np.fromiter(
        (row_of[residue] for peptide in peptides for residue in peptide),
        dtype=np.intp,
        count=len(peptides) * PEPTIDE_LENGTH,
    )
    return blosum[indices].reshape(len(peptides), N_FEATURES)
