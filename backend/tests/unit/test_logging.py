import json
import logging

from proofloom.core.logging import REDACTED, JsonFormatter, redact, request_id_var


def test_redact_nested() -> None:
    data = {
        "email": "a@b.c",
        "password": "hunter2",
        "nested": {"api_key": "k", "ok": 1, "items": [{"access_token": "t"}]},
    }
    out = redact(data)
    assert out["email"] == "a@b.c"
    assert out["password"] == REDACTED
    assert out["nested"]["api_key"] == REDACTED
    assert out["nested"]["ok"] == 1
    assert out["nested"]["items"][0]["access_token"] == REDACTED


def test_json_formatter_includes_request_id_and_redacts_extras() -> None:
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "hello %s", ("x",), None)
    record.password = "hunter2"
    record.user_id = "u1"
    token = request_id_var.set("req-123")
    try:
        line = JsonFormatter().format(record)
    finally:
        request_id_var.reset(token)
    payload = json.loads(line)
    assert payload["msg"] == "hello x"
    assert payload["request_id"] == "req-123"
    assert payload["password"] == REDACTED
    assert payload["user_id"] == "u1"
    assert "hunter2" not in line
