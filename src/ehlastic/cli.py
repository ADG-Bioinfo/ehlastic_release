"""The ``ehlastic`` command."""

from __future__ import annotations

import csv
import sys
from typing import TextIO

import click

from . import __version__
from .encoding import PEPTIDE_LENGTH, normalize
from .model import DEFAULT_THRESHOLD, predict

COLUMNS = ("Sequence", "HLA_E_Binding_Probability", "Is_Bound_to_HLA_E")
HEADER_TOKENS = {"sequence", "peptide", "peptides"}


def read_peptides(handle: TextIO) -> list[str]:
    """Read one peptide per line, skipping lines that are blank.

    Raises :class:`click.UsageError` if the file is not UTF-8 text. A peptide
    list exported as UTF-16 would otherwise either crash with a decoder
    traceback or, without a byte order mark, decode into sequences full of NUL
    characters that score as NA with no explanation.
    """
    try:
        lines = handle.readlines()
    except UnicodeDecodeError as error:
        raise click.UsageError(
            f"{handle.name}: not UTF-8 text ({error.reason}). "
            "Save the peptide list as plain UTF-8 or ASCII."
        ) from error

    peptides = [peptide for peptide in (normalize(line) for line in lines) if peptide]
    if any("\x00" in peptide for peptide in peptides):
        raise click.UsageError(
            f"{handle.name}: contains NUL bytes, so it is probably UTF-16 or binary. "
            "Save the peptide list as plain UTF-8 or ASCII."
        )
    return peptides


def _na_summary(peptides, probabilities) -> str | None:
    wrong_length = sum(
        1
        for peptide, probability in zip(peptides, probabilities)
        if probability is None and len(peptide) != PEPTIDE_LENGTH
    )
    bad_residue = sum(
        1
        for peptide, probability in zip(peptides, probabilities)
        if probability is None and len(peptide) == PEPTIDE_LENGTH
    )
    total = wrong_length + bad_residue
    if total == 0:
        return None

    message = (
        f"{total} of {len(peptides)} peptides were not scored "
        f"({wrong_length} not {PEPTIDE_LENGTH} residues long, "
        f"{bad_residue} with a non-standard residue); "
        "they are in the output with empty values, one row per non-blank input line."
    )
    if peptides and probabilities[0] is None and peptides[0].lower() in HEADER_TOKENS:
        message += (
            f" The first line, {peptides[0]!r}, looks like a column header. "
            "ehlastic kept it as a row so the output has one row per non-blank input line; "
            "delete it from the input to drop it."
        )
    return message


@click.command()
@click.argument("peptides", metavar="INPUT", type=click.File("r", encoding="utf-8-sig"))
@click.option(
    "-o",
    "--output",
    type=click.File("w", encoding="utf-8", lazy=False),
    default="-",
    help="Write the CSV here instead of standard output.",
)
@click.option(
    "--threshold",
    type=click.FloatRange(0.0, 1.0),
    default=DEFAULT_THRESHOLD,
    show_default=True,
    help="Probability above which a peptide is called an HLA-E binder.",
)
@click.version_option(__version__)
def main(peptides: TextIO, output: TextIO, threshold: float) -> None:
    """Predict HLA-E binding for a list of peptides.

    INPUT holds one peptide per line; use - to read standard input. The model
    scores 9-mers of standard amino acids. Every other peptide is kept in the
    output with empty values, so the output has one row per input peptide.
    """
    sequences = read_peptides(peptides)
    predictions = predict(sequences, threshold=threshold)

    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(COLUMNS)
    for sequence, probability, is_binder in predictions:
        if probability is None:
            writer.writerow([sequence, "", ""])
        else:
            writer.writerow([sequence, f"{probability:.4f}", str(is_binder)])

    summary = _na_summary(sequences, [p for _, p, _ in predictions])
    if summary is not None:
        # stdout is block-buffered when it is a pipe or a file, so the warning
        # would otherwise reach the terminal before the rows it describes.
        output.flush()
        click.echo(summary, err=True)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
