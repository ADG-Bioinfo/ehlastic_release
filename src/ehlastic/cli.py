"""The ``ehlastic`` command."""

from __future__ import annotations

import csv
from typing import TextIO

import click

from . import __version__
from .encoding import normalize
from .model import DEFAULT_THRESHOLD, predict

COLUMNS = ("Sequence", "HLA_E_Binding_Probability", "Is_Bound_to_HLA_E")


def read_peptides(handle: TextIO) -> list[str]:
    """Read one peptide per line, skipping lines that are blank."""
    try:
        lines = handle.readlines()
    except UnicodeDecodeError as error:
        raise click.UsageError(
            f"{handle.name}: not UTF-8 text ({error.reason}). "
            "Save the peptide list as plain UTF-8 or ASCII."
        ) from error
    return [peptide for peptide in (normalize(line) for line in lines) if peptide]


@click.command()
@click.argument("input_file", metavar="INPUT", type=click.File("r", encoding="utf-8-sig"))
@click.argument("output_file", metavar="OUTPUT", type=click.File("w", encoding="utf-8"))
@click.option(
    "--threshold",
    type=click.FloatRange(0.0, 1.0),
    default=DEFAULT_THRESHOLD,
    show_default=True,
    help="Probability above which a peptide is called an HLA-E binder.",
)
@click.version_option(__version__)
def main(input_file: TextIO, output_file: TextIO, threshold: float) -> None:
    """Predict HLA-E binding for a list of peptides.

    INPUT holds one peptide per line. OUTPUT receives the CSV. The model
    scores 9-mers of standard amino acids. Every other peptide is kept in the
    output with empty values, so the output has one row per input peptide.
    """
    predictions = predict(read_peptides(input_file), threshold=threshold)

    writer = csv.writer(output_file, lineterminator="\n")
    writer.writerow(COLUMNS)
    for sequence, probability, is_binder in predictions:
        if probability is None:
            writer.writerow([sequence, "", ""])
        else:
            writer.writerow([sequence, f"{probability:.4f}", str(is_binder)])

    not_scored = sum(1 for _, probability, _ in predictions if probability is None)
    if not_scored:
        click.echo(
            f"{not_scored} of {len(predictions)} peptides were not scored. "
            "They are in the output with empty values.",
            err=True,
        )
