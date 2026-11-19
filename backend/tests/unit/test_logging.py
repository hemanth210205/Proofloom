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


def _serialise(**extras: object) -> tuple[str, dict]:
    record = logging.LogRecord("proofloom.llm.service", logging.INFO, __file__, 1, "m", None, None)
    for key, value in extras.items():
        setattr(record, key, value)
    line = JsonFormatter().format(record)
    return line, json.loads(line)


def test_serialised_json_keeps_token_count_metrics() -> None:
    metrics = {"prompt_tokens": 321, "completion_tokens": 45, "estimated_prompt_tokens": 300,
               "prompt_cached_tokens": 200, "allowed_prompt_tokens": 3008, "tokens_used": 366,
               "max_output_tokens": 1024}
    _, payload = _serialise(**metrics)
    for key, value in metrics.items():
        assert payload[key] == value, key


def test_serialised_json_still_redacts_credentials() -> None:
    secrets = {"access_token": "AT-1", "refresh_token": "RT-2", "accessToken": "AT-3",
               "id_token": "IT-4", "csrf-token": "CT-5", "token": "T-6", "jwt_secret": "S-7",
               "Authorization": "Bearer B-8", "api_key": "K-9", "apiKey": "K-10",
               "new_password": "P-11", "x_api_key": "K-12"}
    line, payload = _serialise(**secrets)
    for key, value in secrets.items():
        assert payload[key] == REDACTED, key
        assert value not in line, key


def test_serialised_json_redacts_nested_credentials_but_keeps_nested_counts() -> None:
    line, payload = _serialise(usage={"prompt_tokens": 7, "auth": {"access_token": "AT-X"}})
    assert payload["usage"]["prompt_tokens"] == 7
    assert payload["usage"]["auth"]["access_token"] == REDACTED
    assert "AT-X" not in line
