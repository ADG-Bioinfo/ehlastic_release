# EHLAstic CLI — design

Date: 2026-12-30
Status: approved

## Intent

`ehlastic_release` today ships the EHLAstic HLA-E binding model only as a
notebook. `notebook/example_ehlastic_predict.ipynb` shows how to call the
model, but it hardcodes a Windows `data_dir`, it needs a JupyterLab
environment, and it assumes the caller has already filtered the peptide list
to unique 9-mers.

Make the model executable as a command. A user installs a Python package and
runs `ehlastic` on a peptide list. The command prints the peptide, its HLA-E
binding score, and a binder call.

The notebooks stay. They remain the reproduction path for the manuscript
figures, and they are the reference the CLI is tested against.

## Goals

- `ehlastic peptides.txt` returns predictions, with no data directory and no
  notebook.
- The package installs with `pip` or `uv`, on Linux, macOS and Windows.
- Output has three columns: sequence, binding probability, binder true/false.
- Predictions are numerically identical to the notebook.
- The package still installs and runs in several years.

## Non-goals

- Reproducing the manuscript figures. The notebooks keep that job.
- Training or retraining. The CLI only executes the released coefficients.
- Peptide input other than a plain list. No mzTab, no idXML, no search-engine
  output.
- HLA alleles other than HLA-E. The model is HLA-E specific.

## Anti-goals

These would make the work a failure even if the command runs.

- A silent wrong answer. A peptide the model cannot score must never get a
  number. It gets NA.
- A row count that does not match the input. The user must be able to paste
  the output column back next to their own table.
- A dependency pin that blocks installation into an existing analysis
  environment.

## Constraints

- The released model is `data/EHLAstic_Coefs/ehlastic_final.joblib`: two
  ensembles of 15 `sklearn.linear_model.LogisticRegression` objects, 216
  features each, classes `[0, 1]`. 62 KB.
- The encoding is BLOSUM62 row concatenation: 9 residues x 24 matrix columns
  = 216 features. The matrix lives in
  `data/ProteinAlignment-GapPenaltyTraceback-BLOSUM62Matrix/BLOSUM62.txt`.
- The published score is the elementwise maximum of the two ensemble mean
  probabilities. The published cut-off is 0.98.
- The model accepts 9-mers only. The feature count is fixed at 216.
- `pyproject.toml` currently declares a uv workspace member
  `library/mhcflurry_2.1.5` that is not in the repository. A clean clone
  cannot `uv sync`. mhcflurry is not used for prediction.
- The repository has no LICENSE file.

## Approaches

Three ways to execute the released model.

**A — ship the joblib, pin `scikit-learn==1.3.2`.**
Byte-faithful. Cost: a hard 2023 pin that conflicts with any environment the
user already has, forever.

**B — ship the joblib, allow `scikit-learn>=1.3`.**
Installs next to other tools. Cost: an `InconsistentVersionWarning` on every
run, and a pickle that one sklearn refactor breaks. Carries the pickle risk
without the pin's guarantee.

**C — extract the coefficients to a `.npz`, predict in numpy. CHOSEN.**
The model is linear, so `predict_proba[:, 1]` is
`sigmoid(X @ coef.T + intercept)`. The package then needs numpy and click
only: no pickle, no sklearn, no version pin.

C was verified before this document was written. On the 42 unique Jurkat
9-mers from `Max_Tested_Peptides_CellReports.xlsx`, the numpy path and the
sklearn path differ by at most 3.33e-16, and all 42 binder calls agree
(13 binders at p > 0.98).

The user chose C.

## Decisions

### Package

- Name `ehlastic`, console script `ehlastic`, src layout:
  `src/ehlastic/`.
- Modules: `encoding.py` (BLOSUM62 lookup, peptide validation),
  `model.py` (coefficient loading, scoring), `cli.py` (click),
  `__init__.py` (public API).
- Runtime dependencies: `numpy`, `click`. CSV reading and writing uses the
  standard library. pandas is not needed for prediction.
- `requires-python = ">=3.10"`. The current `>=3.11,<3.12` is a notebook
  constraint, not a model constraint.
- The notebook dependencies move to an optional extra, `[project.optional-
  dependencies] notebook = [pandas, matplotlib, seaborn, jupyterlab,
  openpyxl, scikit-learn==1.3.2, joblib]`. The sklearn pin is correct there,
  because that extra is the reproduction path.
- The `library/mhcflurry_2.1.5` workspace member is removed. mhcflurry is not
  used anywhere in the prediction path.
- Build backend: hatchling, with `src/ehlastic/data/*.npz` and the BLOSUM62
  CSV declared as package data. There is no `[build-system]` today. *My
  call.*
- Version becomes `1.0.0` for the first CLI release. `0.1.0` is the notebook
  project's version. One `pyproject.toml` covers both the CLI package and the
  reproduction extra; splitting them would duplicate metadata for no gain.
  *My call.*
- `requirements.txt` is deleted. It duplicates the 2023 pins, and a pip user
  following it would install the old stack instead of the package. The README
  gives `pip install .` and `pip install '.[notebook]'` instead. *My call.*
- `uv.lock` is regenerated after the dependency change, because removing a
  workspace member and moving dependencies into an extra invalidates it. The
  notebook extra keeps its exact pins (`numpy==1.26.3`, `pandas==2.1.4`,
  `scikit-learn==1.3.2`), so the figure-producing versions are preserved by
  the pins rather than by the lock. *My call.*

### Model data in the package

- `scripts/export_coefficients.py` reads the joblib and writes
  `src/ehlastic/data/ehlastic_coefs.npz`: arrays `l1_coef` (15, 216),
  `l1_intercept` (15,), `l2_coef`, `l2_intercept`, plus the BLOSUM62 matrix
  and its residue order, plus a `source_sha256` of the joblib.
- The script runs once and its output is committed. It needs scikit-learn and
  joblib, so it is a maintainer tool, not part of the install.
- `data/EHLAstic_Coefs/ehlastic_final.joblib` stays in the repository as
  provenance.

### Input

- One peptide per line. A `.txt` and a headerless `.csv` are the same file to
  this tool.
- `-` reads stdin, so the command composes in a pipeline.
- Leading and trailing whitespace is stripped. Blank lines are skipped
  entirely and do not produce an output row.
- Input is uppercased before validation.
- Duplicates are kept. Output rows correspond 1:1 to non-blank input lines,
  in input order.

### Invalid peptides

A peptide is scored only if it is exactly 9 residues long and every residue
is one of the 20 standard amino acids. Anything else gets an output row with
an empty probability and an empty binder call.

- Length other than 9: NA.
- A residue outside the 20 standard amino acids: NA. This includes the
  ambiguity codes `B`, `Z`, `X` and the stop character `*`, which the BLOSUM62
  matrix does contain. *My call:* the matrix can encode them, but the model
  was trained on real peptide sequences, and a score for a peptide containing
  an unknown residue would be a number the user cannot act on. NA is the
  honest answer. Flip this if you disagree — it is one predicate.
- `ehlastic` writes a one-line summary to stderr when any row is NA, giving
  the count and the reason breakdown. stdout stays clean for piping.

### Output

- CSV, columns `Sequence`, `HLA_E_Binding_Probability`, `Is_Bound_to_HLA_E`.
  The first two names match the notebook.
- `Is_Bound_to_HLA_E` is `True` or `False`. The notebook wrote `1.0` and
  `0.0`; the user asked for true/false.
- Probabilities are rounded to 4 decimals, as in the notebook. Rounding is
  presentation only. The binder call uses a strict `>` on the unrounded
  score, which is what the notebook does: it compares
  `Max_Mean_Pred_prob > .98` and rounds the frame afterwards. A peptide at
  0.97996 is therefore not a binder but prints as 0.9800.
- NA is an empty field, which pandas and R both read as missing without
  configuration.
- stdout by default. `-o FILE` writes a file instead. The notebook's
  behaviour of writing `<input>_Ehlastic.csv` next to the input is not kept:
  it is surprising, and it fails on a read-only input directory.

### Options

- `--threshold FLOAT`, default 0.98. The paper's cut-off is the default, not
  a hidden constant.
- `-o, --output FILE`.
- `--version`.
- A single command, not subcommands. The package does one thing. If a second
  job appears later, click makes the move to a group cheap.
- The input argument is required. Bare `ehlastic` prints help and exits 2.

### Exit codes

*My call.* A Nextflow process reads a non-zero exit as a failed task, so an
invalid peptide must not fail the run.

- `0` whenever the input was read and the output was written, including when
  some or all rows are NA, and including an input with zero peptides (header
  only).
- `2` for usage errors and I/O errors: a missing or unreadable input file, an
  unwritable `-o` target, a `--threshold` outside [0, 1].

### Scale

*My call.* Nothing states the expected input size, and a sliding 9-mer list
over a proteome is ~10^7 peptides, which is ~17 GB as a dense float64
`(10^7, 216)` matrix. Scoring is therefore chunked at 50 000 peptides
throughout, in both the library and the CLI, so peak memory is flat and the
question does not need an answer. Chunking is cheap now and awkward to
retrofit later.

### Header lines in the input

*My call.* A `Sequence`, `Peptide` or `peptide` first line is common in real
exports. Under the rules above it is not a valid peptide, so it becomes an NA
row. That is deliberate: silently dropping a line would break the 1:1
row-count contract, which is an anti-goal. The stderr summary names the case
specifically when the first line is NA and looks like a header, so the user
knows to delete it.

### Library API

`predict(peptides, threshold=0.98)`, taking an iterable of peptide strings
and returning a list of `(sequence, probability_or_None, is_binder_or_None)`.
The CLI is a thin wrapper over it. This is what a Nextflow process or another
Python tool imports.

*My call.* `predict` returns full-precision floats. Rounding to 4 decimals
happens in `cli.py` only. A caller that re-thresholds rounded probabilities
would get wrong answers near the cut-off.

### Tests

pytest, under `tests/`.

1. Equivalence: the numpy path matches the sklearn path on the Jurkat 9-mers
   to within 1e-12. Needs the `notebook` extra plus the joblib, so it skips
   when scikit-learn or `data/` is absent.

   *My call.* The 42 unique Jurkat 9-mers are committed as a plain fixture at
   `tests/data/jurkat_9mers.txt`, extracted once from
   `Max_Tested_Peptides_CellReports.xlsx`. The tests must keep working if
   `data/` is ever stripped from the public repo, as the README's
   "not intended as a public redistribution bundle" line anticipates. Only
   the sklearn equivalence test then skips; the golden test still runs.
2. Golden: a committed expected CSV for a small fixed peptide set, compared
   exactly.
3. NA handling: an 8-mer, a 10-mer, a peptide containing `X`, a blank line,
   and a duplicate, all in one input; asserts row count, order and empty
   fields.
4. CLI: click's `CliRunner` for stdin, `-o`, `--threshold` and exit codes.

### README

Rewritten for two audiences. Install and use the CLI first, with pip and with
uv, on any OS. Reproduce the figures second, using the `notebook` extra. The
current PowerShell-only setup section becomes one of the options, not the
only one.

## Left to the builder

- Internal function names and the exact wording of stderr messages.
- Whether `encoding.py` holds the BLOSUM62 matrix as a module constant or
  reads it from the npz. Either is fine.
- Test fixture peptide choice, beyond the Jurkat set the equivalence test
  needs.

## Resolved by the author

- **Redistributing the coefficients inside the wheel: yes.** The author
  confirmed the model coefficients may ship inside the installable package.
  `src/ehlastic/data/ehlastic_coefs.npz` is committed and included as package
  data. The README's "not intended as a public redistribution bundle" line
  refers to the wider `data/` tree, not to the released model.
- **CI: in scope.** Add `.github/workflows/test.yml`. A matrix over
  ubuntu-latest, macos-latest and windows-latest crossed with Python 3.10,
  3.11, 3.12 and 3.13 runs the package tests. One job on ubuntu-latest with
  Python 3.11 additionally installs the `notebook` extra, so the sklearn
  equivalence test runs rather than skips.

## Out of scope, but worth knowing

- The missing LICENSE file. A package published without one is legally
  unusable by others. It blocks a PyPI release.
- Whether this is published to PyPI or installed from the git URL.
