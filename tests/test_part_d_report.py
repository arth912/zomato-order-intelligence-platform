"""Part D report artefact test. REQ-D-15"""
from pathlib import Path

import pytest

pytestmark = pytest.mark.part_d
ROOT = Path(__file__).resolve().parents[1]


def test_report_sections():  # REQ-D-15
    p = ROOT / "reports/partD_support_assistant.md"
    assert p.exists(), "run scripts/partD_assistant_eval.py"
    t = p.read_text()
    for s in ["Ticket triage", "Confusion matrix", "Retriever comparison", "Hit@3", "MRR",
              "Judge", "Refusal threshold", "Guardrails", "Free-path disclaimer", "Limitations"]:
        assert s in t, s
    assert "@" not in t.replace("Hit@", "")  # no emails in the report


def test_eval_script_summary_line_format():  # REQ-D-15
    t = (ROOT / "scripts/partD_assistant_eval.py").read_text()
    assert "triage acc=" in t and "Hit@3=" in t and "MRR=" in t and "threshold=" in t
