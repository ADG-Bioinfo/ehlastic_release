"""Extract the Jurkat 9-mer test fixture from the manuscript's peptide table.

Maintainer tool. It needs the `notebook` extra and the `data/` directory,
which the test suite does not: the fixture it writes is committed so the
tests keep working in a checkout without `data/`.

The selection mirrors `notebook/example_ehlastic_predict.ipynb`: the
`Jurkat_3D12` sheet, length-9 peptides, duplicates dropped in place.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DEFAULT_XLSX = REPO / "data" / "Max_Gerry" / "Max_Tested_Peptides_CellReports.xlsx"
DEFAULT_OUT = REPO / "tests" / "data" / "jurkat_9mers.txt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlsx", type=Path, default=DEFAULT_XLSX)
    parser.add_argument("--sheet", default="Jurkat_3D12")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    sequences = pd.read_excel(args.xlsx, sheet_name=args.sheet)["Peptide_NoModif"]
    nonamers = sequences[sequences.str.len() == 9].drop_duplicates()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(nonamers) + "\n")
    print(f"wrote {len(nonamers)} peptides to {args.out}")


if __name__ == "__main__":
    main()
