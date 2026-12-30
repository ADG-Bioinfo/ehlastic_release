"""Tests for the ehlastic package and command."""

import csv
import hashlib
from functools import reduce
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from ehlastic import predict
from ehlastic.cli import main
from ehlastic.encoding import encode
from ehlastic.model import load_coefficients

DATA = Path(__file__).parent / "data"
JOBLIB = Path(__file__).resolve().parents[1] / "data" / "EHLAstic_Coefs" / "ehlastic_final.joblib"

needs_released_data = pytest.mark.skipif(
    not JOBLIB.exists(), reason="data/ is not present in this checkout"
)


def peptides():
    """The unique 9-mers of the Jurkat_3D12 sheet of Max_Tested_Peptides_CellReports.xlsx,
    as notebook/example_ehlastic_predict.ipynb selects them."""
    return DATA.joinpath("jurkat_9mers.txt").read_text().split()


def test_predictions_match_the_published_jurkat_output():
    with DATA.joinpath("jurkat_expected.csv").open() as handle:
        expected = list(csv.reader(handle))[1:]
    rows = [[s, f"{p:.4f}", str(c)] for s, p, c in predict(peptides())]
    assert rows == expected
    assert sum(c for _, _, c in predict(peptides())) == 13


def test_unscorable_peptides_get_none_and_keep_their_row():
    assert predict(["KLGGALQAK", "KLGGALQA", "KLGGALQAX"]) == [
        predict(["KLGGALQAK"])[0],
        ("KLGGALQA", None, None),
        ("KLGGALQAX", None, None),
    ]


def test_command_writes_the_csv_to_the_output_file(tmp_path):
    peptide_file = tmp_path / "peptides.txt"
    peptide_file.write_text("KLGGALQAK\n\nKLGGALQA\n")
    output = tmp_path / "predictions.csv"

    result = CliRunner().invoke(main, [str(peptide_file), str(output)])

    assert result.exit_code == 0
    assert result.stdout == ""
    rows = output.read_text().strip().splitlines()
    assert rows[0] == "Sequence,HLA_E_Binding_Probability,Is_Bound_to_HLA_E"
    assert rows[1].startswith("KLGGALQAK,")
    assert rows[2] == "KLGGALQA,,"


def test_command_needs_an_input_and_an_output_path(tmp_path):
    peptide_file = tmp_path / "peptides.txt"
    peptide_file.write_text("KLGGALQAK\n")
    assert CliRunner().invoke(main, [str(peptide_file)]).exit_code == 2


@needs_released_data
def test_packaged_coefficients_reproduce_the_released_model():
    sklearn_joblib = pytest.importorskip("joblib")
    pytest.importorskip("sklearn")

    assert load_coefficients().source_sha256 == hashlib.sha256(JOBLIB.read_bytes()).hexdigest()

    coefficients = load_coefficients()
    features = encode(peptides(), coefficients.blosum, coefficients.residues)
    ensembles = sklearn_joblib.load(JOBLIB)
    reference = np.maximum(
        *[
            reduce(lambda a, b: a + b, [e[k].predict_proba(features)[:, 1] for k in range(15)]) / 15
            for e in ensembles
        ]
    )
    ours = np.array([p for _, p, _ in predict(peptides())])
    assert np.abs(reference - ours).max() < 1e-12
