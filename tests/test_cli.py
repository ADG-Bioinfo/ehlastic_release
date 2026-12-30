from click.testing import CliRunner

from ehlastic.cli import main

HEADER = "Sequence,HLA_E_Binding_Probability,Is_Bound_to_HLA_E"


def run(args, stdin=None):
    return CliRunner().invoke(main, args, input=stdin)


def test_reads_stdin_and_writes_csv_to_stdout():
    r = run(["-"], "KLGGALQAK\n")
    assert r.exit_code == 0
    lines = r.stdout.strip().splitlines()
    assert lines[0] == HEADER
    seq, prob, call = lines[1].split(",")
    assert seq == "KLGGALQAK"
    assert len(prob.split(".")[1]) == 4
    assert call in {"True", "False"}


def test_blank_lines_are_skipped_but_duplicates_and_order_are_kept():
    r = run(["-"], "KLGGALQAK\n\n  \nAAAAAAAAA\nKLGGALQAK\n")
    rows = r.stdout.strip().splitlines()[1:]
    assert [row.split(",")[0] for row in rows] == ["KLGGALQAK", "AAAAAAAAA", "KLGGALQAK"]


def test_unscorable_rows_have_empty_fields_and_exit_zero():
    r = run(["-"], "KLGGALQA\nKLGGALQAX\n")
    assert r.exit_code == 0
    assert r.stdout.strip().splitlines()[1:] == ["KLGGALQA,,", "KLGGALQAX,,"]


def test_empty_input_writes_header_only_and_exits_zero():
    r = run(["-"], "")
    assert r.exit_code == 0
    assert r.stdout.strip() == HEADER


def test_header_line_becomes_na_and_is_named_on_stderr():
    r = run(["-"], "Sequence\nKLGGALQAK\n")
    rows = r.stdout.strip().splitlines()[1:]
    assert rows[0] == "SEQUENCE,,"
    assert len(rows) == 2
    assert "looks like a column header" in r.stderr


def test_output_file(tmp_path):
    out = tmp_path / "p.csv"
    r = run(["-", "-o", str(out)], "KLGGALQAK\n")
    assert r.exit_code == 0
    assert out.read_text().strip().splitlines()[0] == HEADER
    assert r.stdout.strip() == ""


def test_utf8_bom_file_is_read(tmp_path):
    p = tmp_path / "p.txt"
    p.write_bytes("KLGGALQAK\r\nAAAAAAAAA\r\n".encode("utf-8-sig"))
    rows = run([str(p)]).stdout.strip().splitlines()[1:]
    assert [row.split(",")[0] for row in rows] == ["KLGGALQAK", "AAAAAAAAA"]
    assert all(row.split(",")[1] != "" for row in rows)


def test_threshold_changes_the_call():
    assert run(["-", "--threshold", "0.0"], "AAAAAAAAA\n").stdout.strip().endswith("True")
    assert run(["-", "--threshold", "1.0"], "AAAAAAAAA\n").stdout.strip().endswith("False")


def test_threshold_out_of_range_exits_2():
    assert run(["-", "--threshold", "1.5"], "KLGGALQAK\n").exit_code == 2


def test_missing_input_file_exits_2(tmp_path):
    assert run([str(tmp_path / "nope.txt")]).exit_code == 2


def test_no_argument_exits_2():
    assert run([]).exit_code == 2


def test_version():
    r = run(["--version"])
    assert r.exit_code == 0 and "1.0.0" in r.stdout


def test_non_utf8_input_exits_2(tmp_path):
    p = tmp_path / "latin1.txt"
    p.write_bytes("KLGGALQAK\nCAFÉPEPTI\n".encode("latin-1"))
    r = run([str(p)])
    assert r.exit_code == 2


def test_utf16_input_exits_2_instead_of_emitting_nul_bytes(tmp_path):
    p = tmp_path / "utf16.txt"
    p.write_bytes("KLGGALQAK\nAAAAAAAAA\n".encode("utf-16-le"))
    r = run([str(p)])
    assert r.exit_code == 2
    assert "\x00" not in r.stdout


def test_unwritable_output_target_exits_2(tmp_path):
    r = run(["-", "-o", str(tmp_path / "missing" / "out.csv")], "KLGGALQAK\n")
    assert r.exit_code == 2


def test_na_summary_says_non_blank_lines():
    r = run(["-"], "KLGGALQAK\n\nKLGGALQA\n")
    assert "non-blank" in r.stderr
