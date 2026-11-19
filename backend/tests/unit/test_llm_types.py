from proofloom.llm import (
    LLMError,
    LLMHealthStatus,
    LLMOutputTruncatedError,
    LLMOutputValidationError,
    LLMResponse,
)


def test_response_truncation_and_throughput() -> None:
    r = LLMResponse(content="{}", model="m", done_reason="length",
                    completion_tokens=100, eval_seconds=5.0)
    assert r.truncated
    assert r.tokens_per_second == 20.0
    assert not LLMResponse(content="{}", model="m", done_reason="stop").truncated
    assert LLMResponse(content="{}", model="m").tokens_per_second is None


def test_health_usable_states() -> None:
    assert LLMHealthStatus.INSTALLED.usable and LLMHealthStatus.LOADED.usable
    assert not LLMHealthStatus.UNAVAILABLE.usable
    assert not LLMHealthStatus.MODEL_NOT_INSTALLED.usable


def test_validation_error_hides_raw_output() -> None:
    secret = "user topic with PRIVATE-DETAIL"
    err = LLMOutputValidationError("invalid", reason="invalid_json", attempts=3, last_output=secret)
    assert err.last_output == secret
    assert secret not in str(err)
    assert secret not in repr(err)
    assert repr(err) == "LLMOutputValidationError(reason='invalid_json', attempts=3)"


def test_truncated_is_a_validation_error() -> None:
    err = LLMOutputTruncatedError("cut", reason="context_budget", attempts=1)
    assert isinstance(err, LLMOutputValidationError)
    assert isinstance(err, LLMError)
