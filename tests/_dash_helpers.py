"""Shared helpers for the Part F dashboard tests (spec F v1)."""
from __future__ import annotations

import json
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DASH = ROOT / "dashboard"


class FormParser(HTMLParser):
    """Collects form controls (input/select/option) and JSON data blocks from index.html."""

    def __init__(self) -> None:
        super().__init__()
        self.controls: list[dict] = []
        self.options: dict[str, list[str]] = {}
        self.json_blocks: dict[str, str] = {}
        self.tags: list[tuple[str, dict]] = []
        self._select: str | None = None
        self._json_id: str | None = None

    def handle_starttag(self, tag, attrs):
        a = {k: (v if v is not None else "") for k, v in attrs}
        self.tags.append((tag, a))
        if tag in {"input", "select", "textarea"} and a.get("name"):
            self.controls.append({"tag": tag, **a})
        if tag == "select":
            self._select = a.get("name")
            self.options.setdefault(self._select or "", [])
        if tag == "option" and self._select:
            self.options[self._select].append(a.get("value", ""))
        if tag == "script" and a.get("type") == "application/json":
            self._json_id = a.get("id")
            self.json_blocks[self._json_id or ""] = ""

    def handle_endtag(self, tag):
        if tag == "select":
            self._select = None
        if tag == "script":
            self._json_id = None

    def handle_data(self, data):
        if self._json_id is not None:
            self.json_blocks[self._json_id] += data


def parse_index() -> FormParser:
    p = FormParser()
    p.feed((DASH / "index.html").read_text())
    return p


def json_block(name: str):
    return json.loads(parse_index().json_blocks[name])
