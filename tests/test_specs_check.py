"""REQ-F-7: spec gate behaviour."""
from pathlib import Path
import pytest
from scripts.check_specs import check

pytestmark = pytest.mark.foundation
ROOT = Path(__file__).resolve().parents[1]

GOOD = """# T
Spec-ID: X        Version: {v}        Status: {s}
Supersedes: none
## Intent
## Requirements
- REQ-X-1: a
## Acceptance criteria
## Test mapping
## Security & data-protection notes
## Out of scope
{extra}"""


def _mk(tmp, name, v=1, s="Draft", extra="", test="# REQ-X-1\n"):
    (tmp / "specs").mkdir(exist_ok=True); (tmp / "tests").mkdir(exist_ok=True)
    (tmp / "specs" / name).write_text(GOOD.format(v=v, s=s, extra=extra))
    (tmp / "tests" / "t.py").write_text(test)


def test_valid_spec_passes(tmp_path):  # REQ-F-7
    _mk(tmp_path, "X.v1.md")
    assert check(tmp_path) == []


def test_untested_req_fails(tmp_path):  # REQ-F-7
    _mk(tmp_path, "X.v1.md", test="# nothing")
    assert any("REQ-X-1" in e for e in check(tmp_path))


def test_missing_section_fails(tmp_path):  # REQ-F-7
    _mk(tmp_path, "X.v1.md")
    p = tmp_path / "specs" / "X.v1.md"
    p.write_text(p.read_text().replace("## Out of scope", ""))
    assert any("Out of scope" in e for e in check(tmp_path))


def test_version_mismatch_fails(tmp_path):  # REQ-F-7
    _mk(tmp_path, "X.v1.md", v=2, extra="## What changed / why")
    assert any("version" in e for e in check(tmp_path))


def test_v2_needs_change_section(tmp_path):  # REQ-F-7
    _mk(tmp_path, "X.v2.md", v=2)
    assert any("What changed" in e for e in check(tmp_path))


def test_old_version_must_be_superseded(tmp_path):  # REQ-F-7
    _mk(tmp_path, "X.v1.md", v=1)
    (tmp_path / "specs" / "X.v2.md").write_text(GOOD.format(v=2, s="Approved", extra="## What changed / why"))
    assert any("older version" in e for e in check(tmp_path))


def test_superseded_chain_ok(tmp_path):  # REQ-F-7
    _mk(tmp_path, "X.v1.md", v=1, s="Superseded by v2")
    (tmp_path / "specs" / "X.v2.md").write_text(GOOD.format(v=2, s="Approved", extra="## What changed / why"))
    assert check(tmp_path) == []


def test_superseded_without_successor_fails(tmp_path):  # REQ-F-7
    _mk(tmp_path, "X.v1.md", s="Superseded by v2")
    assert any("no successor" in e for e in check(tmp_path))


def test_bad_status_fails(tmp_path):  # REQ-F-7
    _mk(tmp_path, "X.v1.md", s="Maybe")
    assert any("status" in e for e in check(tmp_path))


def test_real_specs_ok():  # REQ-F-7
    assert check(ROOT) == []
