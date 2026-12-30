"""EHLAstic: HLA-E binding prediction for 9-mer peptides."""

from .model import DEFAULT_THRESHOLD, Coefficients, load_coefficients, predict, score

__version__ = "1.0.0"

__all__ = [
    "DEFAULT_THRESHOLD",
    "Coefficients",
    "__version__",
    "load_coefficients",
    "predict",
    "score",
]
