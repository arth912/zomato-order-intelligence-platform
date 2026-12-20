"""Part F: theme tokens and contrast.

REQ-F-2 REQ-F-3
"""
from __future__ import annotations

import re

import pytest

from tests._dash_helpers import DASH

pytestmark = pytest.mark.part_f
TOKENS = ["--bg", "--surface", "--line", "--ink", "--muted", "--brand", "--brand-ink", "--ok", "--warn", "--risk"]


def _css() -> str:
    return (DASH / "styles.css").read_text()


def _root_tokens() -> dict[str, str]:
    m = re.search(r":root\s*{([^}]*)}", _css())
    assert m, ":root block missing"
    return dict(re.findall(r"(--[a-z-]+)\s*:\s*(#[0-9a-fA-F]{6})", m.group(1)))


def _lum(hex_: str) -> float:
    rgb = [int(hex_[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(a: str, b: str) -> float:
    la, lb = sorted([_lum(a), _lum(b)], reverse=True)
    return (la + 0.05) / (lb + 0.05)


def test_tokens_defined_once_in_root():  # REQ-F-2
    toks = _root_tokens()
    assert set(TOKENS) <= set(toks), set(TOKENS) - set(toks)
    rest = re.sub(r":root\s*{[^}]*}", "", _css(), count=1)
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b", rest), "hex colour outside :root"
    assert not re.search(r"rgba?\(\s*\d", rest), "raw rgb() outside :root"


def test_system_fonts_only():  # REQ-F-2
    css = _css()
    assert "@font-face" not in css and "@import" not in css
    assert "system-ui" in css


@pytest.mark.parametrize("fg,bg", [
    ("--ink", "--bg"), ("--ink", "--surface"), ("--muted", "--bg"), ("--muted", "--surface"),
    ("#FFFFFF", "--brand"), ("#FFFFFF", "--ok"), ("#FFFFFF", "--risk"),
    ("--brand-ink", "--surface"), ("--ok", "--surface"), ("--warn", "--surface"), ("--risk", "--surface"),
])
def test_text_contrast_aa(fg, bg):  # REQ-F-3
    t = _root_tokens()
    f = t.get(fg, fg)
    b = t.get(bg, bg)
    assert contrast(f, b) >= 4.5, f"{fg} on {bg}: {contrast(f, b):.2f}"
