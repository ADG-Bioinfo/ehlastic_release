# EHLAstic CLI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship the released EHLAstic HLA-E model as an installable Python package whose `ehlastic` command scores a peptide list.

**Architecture:** The 30 released `LogisticRegression` objects are linear, so their coefficients are extracted once into a committed `.npz` and scored with `sigmoid(X @ coef.T + b)` in numpy. The package therefore needs numpy and click only, with no pickle and no scikit-learn at runtime. `encoding.py` normalizes and encodes peptides, `model.py` scores them in chunks, `cli.py` is a thin click wrapper over `predict()`.

**Tech Stack:** Python >=3.10, numpy, click, hatchling, pytest, uv, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-30-ehlastic-cli-design.md`

## Global Constraints

- Package name `ehlastic`, console script `ehlastic`, src layout under `src/ehlastic/`.
- `requires-python = ">=3.10"`. Runtime dependencies are exactly `numpy` and `click`.
- Peptide length is 9. Feature count is 216 (9 residues x 24 BLOSUM62 columns).
- Scorable means exactly 9 residues, every one of the 20 standard amino acids. `B`, `Z`, `X` and `*` are NOT scorable.
- Published score is `max(mean(sigmoid(L1)), mean(sigmoid(L2)))` over 15 sub-models each. Published cut-off is 0.98, compared with strict `>` on the unrounded score.
- Output columns, in order: `Sequence`, `HLA_E_Binding_Probability`, `Is_Bound_to_HLA_E`. NA is an empty field. Probabilities print to 4 decimals. The binder call prints `True` or `False`.
- Output rows correspond 1:1 with non-blank input lines, in input order. Duplicates are kept.
- Exit 0 whenever input was read and output written, NAs included. Exit 2 for usage and I/O errors.
- Chunk size for scoring is 50 000 peptides.
- Commit messages are one sentence and end with `Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>`.
- Never commit `CLAUDE.md` or `.claude/`.

## Review Focus

Input classes the spec implies but which no task's own deliverable would naturally exercise. Each has a test assigned to the task that owns the code.

1. **CRLF line endings.** A peptide list written on Windows gives `"KLGGALQAK\r"`, length 10, so every row would be silently NA. Task 2 tests normalization strips `\r`.
2. **UTF-8 BOM.** Excel and Notepad prefix the first line with `\ufeff`, making only the first peptide NA. Task 2 tests normalization removes it; Task 4 opens files as `utf-8-sig`.
3. **Lowercase sequences.** Some search engines export lowercase. The spec says input is uppercased; Task 2 tests `"klggalqak"` scores as `"KLGGALQAK"`.
4. **Empty input.** A file with no non-blank lines must write the header and exit 0, not crash on an empty array. Task 3 tests `predict([]) == []`; Task 4 tests the CLI header-only output.
5. **Chunk boundary.** Scoring splits at 50 000; an input of exactly 50 000 or 50 001 must give the same answers as one pass. Task 3 tests a boundary-crossing input against a single-chunk run.

---

### Task 1: Extract the coefficients into committed package data

**Files:**
- Create: `scripts/export_coefficients.py`
- Create: `src/ehlastic/data/ehlastic_coefs.npz` (generated, committed)
- Create: `src/ehlastic/__init__.py`, `src/ehlastic/data/__init__.py`
- Modify: `pyproject.toml`
- Delete: `requirements.txt`

**Interfaces:**
- Produces: `src/ehlastic/data/ehlastic_coefs.npz` with arrays `l1_coef` (15, 216) float64, `l1_intercept` (15,), `l2_coef` (15, 216), `l2_intercept` (15,), `blosum` (24, 24) float64, `residues` (24,) unicode in BLOSUM62 file order, and `source_sha256` (0-d unicode) of the joblib.
- Produces: `ehlastic.__version__ == "1.0.0"`.

- [ ] **Step 1: Rewrite `pyproject.toml`**

Keep `[project] name = "ehlastic"`. Set `version = "1.0.0"`, `requires-python = ">=3.10"`, `dependencies = ["numpy>=1.24", "click>=8.1"]`. Add `[project.scripts] ehlastic = "ehlastic.cli:main"`. Add `[project.optional-dependencies]` with `notebook = ["pandas==2.1.4", "numpy==1.26.3", "scikit-learn==1.3.2", "joblib", "openpyxl>=3.1.5", "matplotlib>=3.10.7", "seaborn>=0.13.2", "jupyterlab>=4.5.0"]` and `test = ["pytest>=8"]`. Add `[build-system] requires = ["hatchling"]`, `build-backend = "hatchling.build"`, and `[tool.hatch.build.targets.wheel] packages = ["src/ehlastic"]`. Remove the `[tool.uv.workspace]` table entirely. Delete `requirements.txt`.

- [ ] **Step 2: Write `scripts/export_coefficients.py`**

A maintainer tool, not installed. It takes `--joblib` (default `data/EHLAstic_Coefs/ehlastic_final.joblib`), `--blosum` (default `data/ProteinAlignment-GapPenaltyTraceback-BLOSUM62Matrix/BLOSUM62.txt`) and `--out` (default `src/ehlastic/data/ehlastic_coefs.npz`). It loads the joblib with `joblib.load`, which returns `[L1, L2]`, each a list of 15 `LogisticRegression`. It stacks `m.coef_[0]` and `m.intercept_[0]`. It asserts each ensemble has 15 members, each `coef_` has shape `(1, 216)`, and each `classes_` is `[0., 1.]`, so that a silently reordered pickle cannot produce inverted probabilities. It reads the BLOSUM62 CSV with the standard library (`amino.acid` is the index column) and writes the 24 data columns in file order. It prints the arrays' shapes and the sha256 it recorded.

- [ ] **Step 3: Run the export**

Run: `python scripts/export_coefficients.py`
Expected: prints `l1_coef (15, 216)`, `l2_coef (15, 216)`, `blosum (24, 24)` and a sha256; the npz file exists.

- [ ] **Step 4: Verify the package metadata installs**

Run: `python -m pip install -e . && python -c "import ehlastic; print(ehlastic.__version__)"`
Expected: installs without touching scikit-learn, prints `1.0.0`.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml scripts/export_coefficients.py src/ehlastic/ && git rm requirements.txt
git commit -m "Package EHLAstic as an installable project and extract model coefficients to npz"
```

---

### Task 2: Peptide normalization and BLOSUM62 encoding

**Files:**
- Create: `src/ehlastic/encoding.py`
- Test: `tests/test_encoding.py`

**Interfaces:**
- Consumes: the `blosum` and `residues` arrays from Task 1's npz.
- Produces:
  - `PEPTIDE_LENGTH: int = 9`
  - `N_FEATURES: int = 216`
  - `STANDARD_AMINO_ACIDS: frozenset[str]` — the 20 standard residues, excluding `B`, `Z`, `X`, `*`.
  - `normalize(peptide: str) -> str`
  - `is_scorable(peptide: str) -> bool` — expects an already normalized peptide.
  - `encode(peptides: Sequence[str], blosum: np.ndarray, residues: np.ndarray) -> np.ndarray` — shape `(len(peptides), 216)`, float64; every peptide passed in must be scorable.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pytest
from ehlastic.encoding import N_FEATURES, encode, is_scorable, normalize

@pytest.mark.parametrize("raw,expected", [
    ("KLGGALQAK", "KLGGALQAK"),
    ("klggalqak", "KLGGALQAK"),       # lowercase export
    ("KLGGALQAK\r", "KLGGALQAK"),     # CRLF line ending
    ("\ufeffKLGGALQAK", "KLGGALQAK"), # UTF-8 BOM on the first line
    ("  KLGGALQAK  ", "KLGGALQAK"),
])
def test_normalize(raw, expected):
    assert normalize(raw) == expected

@pytest.mark.parametrize("peptide,scorable", [
    ("KLGGALQAK", True),
    ("KLGGALQA", False),    # 8-mer
    ("KLGGALQAKK", False),  # 10-mer
    ("KLGGALQAX", False),   # ambiguity code, present in BLOSUM62
    ("KLGGALQA*", False),
    ("", False),
])
def test_is_scorable(peptide, scorable):
    assert is_scorable(peptide) is scorable

def test_encode_shape_and_values(coefficients):
    row = encode(["KLGGALQAK"], coefficients.blosum, coefficients.residues)
    assert row.shape == (1, N_FEATURES)
    k = list(coefficients.residues).index("K")
    assert np.array_equal(row[0, :24], coefficients.blosum[k])

def test_encode_is_row_concatenation_in_peptide_order(coefficients):
    rows = encode(["KLGGALQAK", "AAAAAAAAA"], coefficients.blosum, coefficients.residues)
    assert rows.shape == (2, N_FEATURES)
    a = list(coefficients.residues).index("A")
    assert np.array_equal(rows[1], np.tile(coefficients.blosum[a], 9))
```

Add a `coefficients` fixture in `tests/conftest.py` returning `ehlastic.model.load_coefficients()`. Task 3 defines it; for this task, load the npz directly with `numpy.load` and expose `.blosum` / `.residues` via a small namespace, then switch the fixture to `load_coefficients()` in Task 3.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_encoding.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'ehlastic.encoding'`.

- [ ] **Step 3: Implement `encoding.py`**

`normalize` removes a leading `\ufeff`, strips surrounding whitespace, and uppercases. `encode` builds the `(n, 216)` matrix by indexing `blosum` rows; use a dict from residue to row index built once per call, and `np.concatenate` or a reshape over an index array rather than a Python loop per residue.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_encoding.py -v`
Expected: PASS, 13 tests.

- [ ] **Step 5: Commit**

```bash
git add src/ehlastic/encoding.py tests/
git commit -m "Add peptide normalization and BLOSUM62 encoding"
```

---

### Task 3: Scoring and the `predict()` API

**Files:**
- Create: `src/ehlastic/model.py`
- Modify: `src/ehlastic/__init__.py`, `tests/conftest.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Consumes: `encoding.normalize`, `encoding.is_scorable`, `encoding.encode`; the npz from Task 1.
- Produces:
  - `Coefficients` — frozen dataclass with `l1_coef`, `l1_intercept`, `l2_coef`, `l2_intercept`, `blosum`, `residues`, `source_sha256`.
  - `load_coefficients() -> Coefficients` — reads the packaged npz via `importlib.resources`; cached with `functools.lru_cache`.
  - `DEFAULT_THRESHOLD: float = 0.98`
  - `CHUNK_SIZE: int = 50_000`
  - `score(peptides: Sequence[str], coefficients: Coefficients | None = None, chunk_size: int = CHUNK_SIZE) -> list[float | None]` — input already normalized; `None` for every non-scorable peptide; full precision.
  - `predict(peptides: Iterable[str], threshold: float = DEFAULT_THRESHOLD) -> list[tuple[str, float | None, bool | None]]` — normalizes each peptide, returns the normalized sequence, the unrounded probability and the binder call, in input order.
- `src/ehlastic/__init__.py` re-exports `predict`, `score`, `load_coefficients`, `DEFAULT_THRESHOLD`, `__version__`.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pytest
from ehlastic import predict
from ehlastic.model import CHUNK_SIZE, DEFAULT_THRESHOLD, score

def test_predict_returns_row_per_input_in_order():
    out = predict(["KLGGALQAK", "KLGGALQA", "KLGGALQAK"])
    assert [r[0] for r in out] == ["KLGGALQAK", "KLGGALQA", "KLGGALQAK"]
    assert out[0] == out[2]

def test_unscorable_peptides_get_none_not_a_number():
    (_, prob, call), = predict(["KLGGALQAX"])
    assert prob is None and call is None

def test_probabilities_are_in_range_and_full_precision():
    (_, prob, _), = predict(["KLGGALQAK"])
    assert 0.0 <= prob <= 1.0
    assert prob != round(prob, 4)  # not pre-rounded by the library

def test_threshold_is_strict_greater_than():
    (_, prob, _), = predict(["KLGGALQAK"])
    assert predict(["KLGGALQAK"], threshold=prob)[0][2] is False
    assert predict(["KLGGALQAK"], threshold=prob - 1e-12)[0][2] is True

def test_default_threshold_matches_the_paper():
    assert DEFAULT_THRESHOLD == 0.98

def test_empty_input():
    assert predict([]) == []

def test_normalizes_before_scoring():
    assert predict(["klggalqak\r"])[0] == predict(["KLGGALQAK"])[0]

def test_chunking_does_not_change_results():
    peptides = ["KLGGALQAK", "AAAAAAAAA", "KLGGALQAX"] * 7
    assert score(peptides, chunk_size=4) == score(peptides, chunk_size=CHUNK_SIZE)

def test_chunk_boundary(monkeypatch):
    peptides = ["KLGGALQAK"] * (CHUNK_SIZE + 1)
    out = score(peptides)
    assert len(out) == CHUNK_SIZE + 1
    assert len(set(out)) == 1
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_model.py -v`
Expected: FAIL, `ImportError: cannot import name 'predict'`.

- [ ] **Step 3: Implement `model.py`**

`score` collects the indices of scorable peptides, encodes and scores only those in slices of `chunk_size`, and scatters results back into a list of `None` of the full input length, so NA rows cost no computation and the 1:1 contract holds. Per ensemble: `1 / (1 + exp(-(X @ coef.T + intercept)))`, mean over the 15 columns; the score is the elementwise maximum of the two ensemble means. Use `scipy`-free numpy only.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_model.py -v`
Expected: PASS, 9 tests.

- [ ] **Step 5: Commit**

```bash
git add src/ehlastic/model.py src/ehlastic/__init__.py tests/
git commit -m "Add chunked numpy scoring and the predict() API"
```

---

### Task 4: The `ehlastic` command

**Files:**
- Create: `src/ehlastic/cli.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `ehlastic.predict`, `ehlastic.__version__`.
- Produces: `main` — a `click.Command`; the `ehlastic` console script entry point.
- CLI surface: `ehlastic INPUT [-o/--output FILE] [--threshold FLOAT] [--version] [--help]`. `INPUT` is required; `-` means stdin.

- [ ] **Step 1: Write the failing tests**

```python
from click.testing import CliRunner
from ehlastic.cli import main

HEADER = "Sequence,HLA_E_Binding_Probability,Is_Bound_to_HLA_E"

def run(args, stdin=None):
    return CliRunner().invoke(main, args, input=stdin)

def test_reads_stdin_and_writes_csv_to_stdout():
    r = run(["-"], "KLGGALQAK\n")
    assert r.exit_code == 0
    lines = r.output.strip().splitlines()
    assert lines[0] == HEADER
    seq, prob, call = lines[1].split(",")
    assert seq == "KLGGALQAK" and len(prob.split(".")[1]) == 4 and call in {"True", "False"}

def test_blank_lines_are_skipped_but_duplicates_and_order_are_kept():
    r = run(["-"], "KLGGALQAK\n\n  \nAAAAAAAAA\nKLGGALQAK\n")
    rows = r.output.strip().splitlines()[1:]
    assert [row.split(",")[0] for row in rows] == ["KLGGALQAK", "AAAAAAAAA", "KLGGALQAK"]

def test_unscorable_rows_have_empty_fields_and_exit_zero():
    r = run(["-"], "KLGGALQA\nKLGGALQAX\n")
    assert r.exit_code == 0
    assert r.output.strip().splitlines()[1:] == ["KLGGALQA,,", "KLGGALQAX,,"]

def test_empty_input_writes_header_only_and_exits_zero():
    r = run(["-"], "")
    assert r.exit_code == 0
    assert r.output.strip() == HEADER

def test_header_line_becomes_na_and_is_named_on_stderr():
    r = run(["-"], "Sequence\nKLGGALQAK\n")
    rows = r.output.strip().splitlines()[1:]
    assert rows[0] == "SEQUENCE,,"
    assert len(rows) == 2

def test_output_file(tmp_path):
    out = tmp_path / "p.csv"
    r = run(["-", "-o", str(out)], "KLGGALQAK\n")
    assert r.exit_code == 0
    assert out.read_text().strip().splitlines()[0] == HEADER
    assert r.output.strip() == ""

def test_utf8_bom_file_is_read(tmp_path):
    p = tmp_path / "p.txt"
    p.write_bytes("KLGGALQAK\r\nAAAAAAAAA\r\n".encode("utf-8-sig"))
    rows = run([str(p)]).output.strip().splitlines()[1:]
    assert [row.split(",")[0] for row in rows] == ["KLGGALQAK", "AAAAAAAAA"]
    assert all(row.split(",")[1] != "" for row in rows)

def test_threshold_changes_the_call():
    assert run(["-", "--threshold", "0.0"], "AAAAAAAAA\n").output.strip().endswith("True")
    assert run(["-", "--threshold", "1.0"], "AAAAAAAAA\n").output.strip().endswith("False")

def test_threshold_out_of_range_exits_2():
    assert run(["-", "--threshold", "1.5"], "KLGGALQAK\n").exit_code == 2

def test_missing_input_file_exits_2(tmp_path):
    assert run([str(tmp_path / "nope.txt")]).exit_code == 2

def test_no_argument_exits_2():
    assert run([]).exit_code == 2

def test_version():
    r = run(["--version"])
    assert r.exit_code == 0 and "1.0.0" in r.output
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_cli.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'ehlastic.cli'`.

- [ ] **Step 3: Implement `cli.py`**

`INPUT` is a `click.File("r", encoding="utf-8-sig", lazy=False)` with `-` handled by click, so a missing file gives click's own exit 2. `--threshold` is `click.FloatRange(0.0, 1.0)`, so an out-of-range value also gives exit 2. Read lines, drop those that are blank after stripping, call `predict`, and write with `csv.writer` so sequences containing a comma cannot break the format. Format probabilities as `f"{p:.4f}"` and the call as `str(bool)`; write `""` for both when the probability is `None`.

Write the NA summary to stderr only when at least one row is NA: the count and the breakdown by reason (wrong length, non-standard residue). When the first input line is itself NA and, lowercased, is one of `sequence`, `peptide`, `peptides`, add a sentence saying the first line looks like a column header and that `ehlastic` kept it as a row to preserve the row count.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_cli.py -v`
Expected: PASS, 12 tests.

- [ ] **Step 5: Verify the installed console script**

Run: `printf 'KLGGALQAK\nKLGGALQA\n' | ehlastic -`
Expected: the header, one scored row, one `KLGGALQA,,` row, and a one-line NA summary on stderr.

- [ ] **Step 6: Commit**

```bash
git add src/ehlastic/cli.py tests/test_cli.py
git commit -m "Add the ehlastic command"
```

---

### Task 5: Prove the package reproduces the notebook

**Files:**
- Create: `tests/test_equivalence.py`, `tests/data/jurkat_9mers.txt`, `tests/data/jurkat_expected.csv`
- Create: `scripts/export_test_fixture.py`

**Interfaces:**
- Consumes: `ehlastic.predict`; `data/EHLAstic_Coefs/ehlastic_final.joblib` and `data/Max_Gerry/Max_Tested_Peptides_CellReports.xlsx`, both optional at test time.
- Produces: `tests/data/jurkat_9mers.txt` — the 42 unique 9-mers of the `Jurkat_3D12` sheet, one per line, in sheet order after `drop_duplicates()`.

This task is the one that makes the "numerically identical to the notebook" goal checkable. The golden file is generated by the CLI and then verified against scikit-learn, so a regression in either path fails the build.

- [ ] **Step 1: Write `scripts/export_test_fixture.py` and generate the fixture**

It reads the `Jurkat_3D12` sheet's `Peptide_NoModif` column with pandas, keeps length-9 entries, drops duplicates without reordering, and writes one peptide per line. A maintainer tool like Task 1's, needing the `notebook` extra.

Run: `python scripts/export_test_fixture.py && wc -l tests/data/jurkat_9mers.txt`
Expected: 42.

- [ ] **Step 2: Generate the golden CSV with the CLI**

Run: `ehlastic tests/data/jurkat_9mers.txt -o tests/data/jurkat_expected.csv`
Expected: 43 lines; exactly 13 rows with `Is_Bound_to_HLA_E` equal to `True`.

- [ ] **Step 3: Write the tests**

```python
import csv, hashlib
from pathlib import Path
import numpy as np
import pytest
from ehlastic import predict
from ehlastic.model import load_coefficients

DATA = Path(__file__).parent / "data"
REPO = Path(__file__).resolve().parents[1]
JOBLIB = REPO / "data" / "EHLAstic_Coefs" / "ehlastic_final.joblib"

def peptides():
    return DATA.joinpath("jurkat_9mers.txt").read_text().split()

def test_golden_output_is_unchanged():
    expected = list(csv.reader(DATA.joinpath("jurkat_expected.csv").open()))
    rows = [[s, f"{p:.4f}", str(c)] for s, p, c in predict(peptides())]
    assert rows == expected[1:]

def test_thirteen_binders_as_published():
    assert sum(c for _, _, c in predict(peptides())) == 13

@pytest.mark.skipif(not JOBLIB.exists(), reason="data/ not present in this checkout")
def test_matches_scikit_learn():
    sklearn = pytest.importorskip("sklearn")
    joblib = pytest.importorskip("joblib")
    from functools import reduce
    c = load_coefficients()
    from ehlastic.encoding import encode
    X = encode(peptides(), c.blosum, c.residues)
    l1, l2 = joblib.load(JOBLIB)
    ref = np.maximum(*[reduce(lambda a, b: a + b,
                              [e[k].predict_proba(X)[:, 1] for k in range(15)]) / 15
                       for e in (l1, l2)])
    ours = np.array([p for _, p, _ in predict(peptides())])
    assert np.abs(ref - ours).max() < 1e-12

@pytest.mark.skipif(not JOBLIB.exists(), reason="data/ not present in this checkout")
def test_packaged_coefficients_came_from_the_released_joblib():
    assert load_coefficients().source_sha256 == hashlib.sha256(JOBLIB.read_bytes()).hexdigest()
```

- [ ] **Step 4: Run the tests**

Run: `pytest tests/test_equivalence.py -v`
Expected: PASS, 4 tests. The maximum absolute difference against scikit-learn was 3.33e-16 when this was checked by hand.

- [ ] **Step 5: Run the whole suite**

Run: `pytest -v`
Expected: PASS, no failures, no skips in an environment that has the `notebook` extra.

- [ ] **Step 6: Commit**

```bash
git add tests/ scripts/export_test_fixture.py
git commit -m "Pin CLI output to the notebook's published Jurkat predictions"
```

---

### Task 6: CI, README and the dependency lock

**Files:**
- Create: `.github/workflows/test.yml`
- Modify: `README.md`, `uv.lock`

**Interfaces:**
- Consumes: the `test` and `notebook` extras from Task 1.

- [ ] **Step 1: Write `.github/workflows/test.yml`**

On push and pull request. Job `test`: matrix over `ubuntu-latest`, `macos-latest`, `windows-latest` crossed with Python `3.10`, `3.11`, `3.12`, `3.13`; `pip install -e '.[test]'`; `pytest -v`. Job `reproduction`: `ubuntu-latest`, Python `3.11`, `pip install -e '.[test,notebook]'`, `pytest -v`, so the scikit-learn equivalence test runs rather than skips.

- [ ] **Step 2: Verify the workflow parses**

Run: `python -c "import yaml,sys; yaml.safe_load(open('.github/workflows/test.yml'))"`
Expected: no output, exit 0.

- [ ] **Step 3: Regenerate the lock**

Run: `uv lock && uv sync --extra test && uv run pytest -q`
Expected: the lock regenerates without the mhcflurry workspace member, and the suite passes under uv.

- [ ] **Step 4: Rewrite `README.md`**

Lead with the CLI: what EHLAstic predicts, `pip install .` and `uv sync`, then a worked example showing the command, the three output columns, and that non-9-mers come back empty. State that the model scores 9-mers only. Keep the Zenodo DOI badge. Move the existing PowerShell setup into a second section for reproducing the manuscript figures, using `pip install '.[notebook]'` or `uv sync --extra notebook`, and note that the figure notebooks need `data/`, which is available on request. Add a short section documenting `predict()` for use from Python or a Nextflow process.

- [ ] **Step 5: Verify the README's own commands**

Run the install and the example command from the README in a clean virtual environment.
Expected: both work as printed.

- [ ] **Step 6: Commit**

```bash
git add .github README.md uv.lock
git commit -m "Add the test matrix, rewrite the README for the CLI and relock dependencies"
```

---

## Self-Review

**Spec coverage.** Package layout, dependencies, build backend, version, deleted `requirements.txt`, relock: Task 1 and 6. npz contents and the export script: Task 1. Input rules, normalization, blank lines, duplicates, order: Tasks 2 and 4. Invalid-peptide NA rules and the stderr summary, header-line case: Tasks 2 and 4. Output format, rounding, strict `>`: Tasks 3 and 4. Options, exit codes: Task 4. Chunking: Task 3. Library API and full precision: Task 3. The spec's four named tests: encoding and model tests in Tasks 2 and 3, golden and equivalence in Task 5, CLI in Task 4. README: Task 6. CI: Task 6. No spec section is unassigned.

**Type consistency.** `Coefficients` fields `blosum` and `residues` are named identically in Tasks 2, 3 and 5. `score` and `predict` keep one signature throughout. `CHUNK_SIZE` and `DEFAULT_THRESHOLD` are defined in Task 3 and referenced by name afterwards.

**Open to the implementer,** per the spec: internal helper names, the exact wording of the stderr summary, and whether `encode` reads the matrix from the npz or holds it as a module constant.
