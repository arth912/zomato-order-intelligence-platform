"""REQ-F-2 REQ-F-3 REQ-F-4: redaction and pseudonymisation."""
import pytest
from src.security.redact import redact_text, redact_record, pseudonymise

pytestmark = pytest.mark.security


def test_masks_email():  # REQ-F-2
    assert "a.b@x.com" not in redact_text("mail a.b@x.com now")
    assert "[EMAIL]" in redact_text("mail a.b@x.com now")


def test_masks_phone():  # REQ-F-2
    out = redact_text("call 9876543210 please")
    assert "9876543210" not in out and "[PHONE]" in out


def test_masks_phone_with_country_code():  # REQ-F-2
    assert "9876543210" not in redact_text("+91 9876543210")


@pytest.mark.parametrize("card", ["4111111111111111", "4111 1111 1111 1111", "4111-1111-1111-1111"])
def test_masks_card(card):  # REQ-F-2
    out = redact_text(f"card {card} used")
    assert "[CARD]" in out and "4111" not in out


def test_card_not_misread_as_phone():  # REQ-F-2
    assert "[PHONE]" not in redact_text("4111111111111111")


def test_leaves_normal_text_and_short_numbers():  # REQ-F-2
    s = "Order 12345 delayed by 40 minutes, INR 1,240"
    assert redact_text(s) == s


def test_redact_text_non_string_passthrough():  # REQ-F-2
    assert redact_text(5) == 5


def test_record_masks_sensitive_keys():  # REQ-F-3
    r = redact_record({"password": "x", "api_key": "k", "request_body": {"a": 1}, "items": 2})
    assert r["password"] == r["api_key"] == r["request_body"] == "[REDACTED]"
    assert r["items"] == 2


def test_record_recurses_and_masks_strings():  # REQ-F-3
    r = redact_record({"meta": [{"note": "reach me at u@x.org"}], "n": 1})
    assert "u@x.org" not in str(r)


def test_record_does_not_mutate_input():  # REQ-F-3
    d = {"token": "t"}
    redact_record(d)
    assert d["token"] == "t"


def test_pseudonym_deterministic_and_keyed():  # REQ-F-4
    a = pseudonymise(42, key="k1")
    assert a == pseudonymise(42, key="k1")
    assert a != pseudonymise(42, key="k2")
    assert a != pseudonymise(43, key="k1")
    assert "42" != a and len(a) == 16


def test_pseudonym_requires_key(monkeypatch):  # REQ-F-4
    monkeypatch.delenv("PSEUDONYM_KEY", raising=False)
    with pytest.raises(ValueError):
        pseudonymise(1)


def test_pseudonym_rejects_placeholder_key(monkeypatch):  # REQ-F-4
    monkeypatch.setenv("PSEUDONYM_KEY", "change-me-to-a-random-64-hex-string")
    with pytest.raises(ValueError):
        pseudonymise(1)


def test_pseudonym_uses_env(monkeypatch):  # REQ-F-4
    monkeypatch.setenv("PSEUDONYM_KEY", "real-key-123")
    assert pseudonymise(7) == pseudonymise(7, key="real-key-123")
