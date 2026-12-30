[![DOI](https://zenodo.org/badge/1378733934.svg)](https://doi.org/10.5281/zenodo.22974488)

# EHLAstic

EHLAstic predicts whether a peptide binds HLA-E. It takes 9-mer peptide
sequences and returns a binding probability and a binder call.

This repository holds two things:

1. The `ehlastic` command, for running predictions on your own peptides.
2. The notebooks that reproduce the manuscript figures.

## Install the command

With `pip`:

```bash
pip install .
```

With `uv`:

```bash
uv sync
```

`uv sync` installs the command inside `.venv`, so call it with `uv run
ehlastic ...` or activate the environment first. The `pip` route puts
`ehlastic` on your `PATH` directly.

Python 3.10 or later. The command depends on `numpy` and `click` only, so it
installs into an existing analysis environment without pinning it.

## Use the command

Write one peptide per line:

```text
RFPPTPPLF
VMAPRTLLL
ILGPPPPSF
```

Then run:

```bash
ehlastic peptides.txt
```

```csv
Sequence,HLA_E_Binding_Probability,Is_Bound_to_HLA_E
RFPPTPPLF,0.9993,True
VMAPRTLLL,1.0000,True
ILGPPPPSF,0.9929,True
```

Output goes to standard output, so it composes in a pipeline:

```bash
cut -f2 search_results.tsv | ehlastic - > predictions.csv
```

### Options

| Option | Meaning |
|---|---|
| `INPUT` | Peptide list, one per line. `-` reads standard input. |
| `-o, --output FILE` | Write the CSV to a file instead of standard output. |
| `--threshold FLOAT` | Probability above which a peptide is a binder. Default `0.98`, the published cut-off. |
| `--version` | Print the version. |

### Peptides the model cannot score

EHLAstic scores 9-mers of the 20 standard amino acids. Any other peptide is
kept in the output with empty values, and `ehlastic` writes a summary to
standard error:

```csv
Sequence,HLA_E_Binding_Probability,Is_Bound_to_HLA_E
VMAPRTLLL,1.0000,True
VMAPRTLL,,
VMAPRTLLX,,
```

The output always has one row per input peptide, in input order, duplicates
included, so you can paste a column back next to your own table. Blank lines
are skipped. If your file has a column header, it becomes an empty row:
delete the header line to drop it.

## Use it from Python

```python
from ehlastic import predict

for sequence, probability, is_binder in predict(["VMAPRTLLL", "VMAPRTLL"]):
    print(sequence, probability, is_binder)
```

`predict` returns full-precision probabilities, and `None` for a peptide it
cannot score. It takes `threshold=` if you want a cut-off other than 0.98.

## Reproduce the manuscript figures

The figure notebooks need more dependencies and the `data/` directory.

```bash
pip install '.[notebook]'
```

or

```bash
uv sync --extra notebook
```

Then start JupyterLab and run the notebooks in `notebook/`:

- `fig_model.ipynb`
- `fig_jurkat.ipynb`
- `fig_location.ipynb`
- `fig_aml_all_pbmc.ipynb`

Figures are written to `figure/`.

`notebook/example_ehlastic_predict.ipynb` shows the original prediction code
that the `ehlastic` command replaces.

The `data/` directory is not intended as a public redistribution bundle and
will be made available upon request. The command itself does not need it: the
model coefficients ship inside the package.

### Windows PowerShell

If PowerShell blocks virtual environment activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

## Tests

```bash
pip install '.[test]'
pytest
```

With the `notebook` extra and `data/` present, the suite also checks that the
packaged coefficients reproduce the released scikit-learn model exactly, and
that the command still returns the manuscript's 13 HLA-E binders among the 42
tested Jurkat 9-mers.

## How the model is packaged

The released model, `data/EHLAstic_Coefs/ehlastic_final.joblib`, is two
ensembles of 15 logistic regressions. Logistic regression keeps only
coefficients and intercepts, so `scripts/export_coefficients.py` extracts them
once into `src/ehlastic/data/ehlastic_coefs.npz`, which the package scores with
numpy. The package therefore needs neither a pickle nor scikit-learn, and the
archive records the SHA-256 of the joblib it came from.
