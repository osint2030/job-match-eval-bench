import httpx
import pytest
from pydantic import BaseModel, Field

from jobmatch.config import Settings
from jobmatch.llm import HttpTransport, LLMClient, LLMError


class Verdict(BaseModel):
    reasoning: str
    score: int = Field(ge=0, le=3)


def reply(content: str, pt: int = 10, ct: int = 5) -> dict:
    return {
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": pt, "completion_tokens": ct},
    }


class FakeTransport:
    def __init__(self, *responses: dict):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def __call__(self, payload: dict) -> dict:
        self.calls.append(payload)
        return self.responses.pop(0)


@pytest.fixture
def settings(tmp_path):
    return Settings(base_url="http://x", api_key="k", model="m1", cache_dir=tmp_path / "cache")


MSGS = [{"role": "user", "content": "rate this"}]


def test_returns_validated_instance(settings):
    t = FakeTransport(reply('{"reasoning": "ok", "score": 2}'))
    out = LLMClient(settings, t).complete(MSGS, Verdict)
    assert out == Verdict(reasoning="ok", score=2)
    assert t.calls[0]["response_format"] == {"type": "json_object"}
    assert t.calls[0]["temperature"] == 0.0


def test_cache_hit_makes_no_call_and_keeps_token_counts(settings):
    t = FakeTransport(reply('{"reasoning": "ok", "score": 3}', pt=42, ct=7))
    client = LLMClient(settings, t)
    first = client.complete_with_usage(MSGS, Verdict)
    assert not first.cached

    t2 = FakeTransport()  # any call would raise IndexError
    second = LLMClient(settings, t2).complete_with_usage(MSGS, Verdict)
    assert second.cached and t2.calls == []
    assert second.parsed == first.parsed
    assert (second.prompt_tokens, second.completion_tokens) == (42, 7)
    assert second.latency_s == first.latency_s


def test_cache_key_depends_on_model_messages_and_temperature(settings, tmp_path):
    good = reply('{"reasoning": "ok", "score": 1}')
    t = FakeTransport(good, good, good, good)
    LLMClient(settings, t).complete(MSGS, Verdict)
    other_model = Settings(**{**settings.__dict__, "model": "m2"})
    LLMClient(other_model, t).complete(MSGS, Verdict)
    LLMClient(settings, t).complete([{"role": "user", "content": "other"}], Verdict)
    LLMClient(settings, t).complete(MSGS, Verdict, temperature=0.7)
    assert len(t.calls) == 4


def test_strips_markdown_fences(settings):
    t = FakeTransport(reply('```json\n{"reasoning": "ok", "score": 0}\n```'))
    assert LLMClient(settings, t).complete(MSGS, Verdict).score == 0


def test_invalid_output_gets_one_repair_retry(settings):
    t = FakeTransport(
        reply('{"reasoning": "ok", "score": 9}', pt=10, ct=5),
        reply('{"reasoning": "ok", "score": 3}', pt=20, ct=6),
    )
    c = LLMClient(settings, t).complete_with_usage(MSGS, Verdict)
    assert c.parsed.score == 3
    assert len(t.calls) == 2
    assert (c.prompt_tokens, c.completion_tokens) == (30, 11)  # usage of both calls
    assert t.calls[1]["messages"][-1]["role"] == "user"


def test_invalid_twice_raises_and_caches_nothing(settings):
    bad = reply("not json")
    t = FakeTransport(bad, bad)
    with pytest.raises(LLMError):
        LLMClient(settings, t).complete(MSGS, Verdict)
    assert not list(settings.cache_dir.rglob("*.json"))


def test_missing_model_raises(settings):
    no_model = Settings(**{**settings.__dict__, "model": ""})
    with pytest.raises(LLMError, match="LLM_MODEL"):
        LLMClient(no_model, FakeTransport()).complete(MSGS, Verdict)


def test_http_transport_requires_api_key(settings):
    with pytest.raises(LLMError, match="LLM_API_KEY"):
        HttpTransport(Settings(**{**settings.__dict__, "api_key": ""}))


def test_http_transport_retries_rate_limits_then_succeeds(settings):
    statuses = iter([429, 503, 200])
    seen_auth = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers["authorization"])
        status = next(statuses)
        if status == 200:
            return httpx.Response(200, json=reply("{}"))
        return httpx.Response(status, headers={"retry-after": "3"} if status == 429 else {})

    sleeps: list[float] = []
    transport = HttpTransport(
        settings, client=httpx.Client(transport=httpx.MockTransport(handler)), sleep=sleeps.append
    )
    assert transport({"x": 1})["choices"][0]["message"]["content"] == "{}"
    assert sleeps == [3.0, 2.0**1]
    assert set(seen_auth) == {"Bearer k"}


def test_http_transport_retries_dropped_connections(settings):
    attempts = iter([httpx.RemoteProtocolError("Server disconnected"), httpx.ReadTimeout("slow")])

    def handler(request: httpx.Request) -> httpx.Response:
        try:
            raise next(attempts)
        except StopIteration:
            return httpx.Response(200, json=reply("{}"))

    sleeps: list[float] = []
    transport = HttpTransport(
        settings, client=httpx.Client(transport=httpx.MockTransport(handler)), sleep=sleeps.append
    )
    assert transport({})["choices"][0]["message"]["content"] == "{}"
    assert sleeps == [1.0, 2.0]

    always_down = httpx.Client(
        transport=httpx.MockTransport(lambda r: (_ for _ in ()).throw(httpx.ConnectError("down")))
    )
    with pytest.raises(LLMError, match="gave up.*ConnectError"):
        HttpTransport(settings, client=always_down, max_retries=2, sleep=lambda s: None)({})


def test_http_transport_gives_up_and_fails_fast_on_client_errors(settings):
    always_429 = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(429)))
    with pytest.raises(LLMError, match="gave up"):
        HttpTransport(settings, client=always_429, max_retries=2, sleep=lambda s: None)({})

    bad_request = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(400)))
    with pytest.raises(LLMError, match="HTTP 400"):
        HttpTransport(settings, client=bad_request, sleep=lambda s: None)({})


DAILY_429 = (
    '[{"error": {"code": 429, "message": "You exceeded your current quota.\\n* Quota exceeded for '
    "metric: generate_content_free_tier_requests, limit: 500, model: m. Generate content requests "
    'per day limit exceeded on Free Tier.\\nPlease retry in 13h40m40.35s."}}]'
)


def test_daily_quota_stops_immediately_without_retrying(settings):
    from jobmatch.llm import QuotaExceededError

    calls, sleeps = [], []

    def handler(request):
        calls.append(1)
        return httpx.Response(429, text=DAILY_429)

    transport = HttpTransport(
        settings, client=httpx.Client(transport=httpx.MockTransport(handler)), sleep=sleeps.append
    )
    with pytest.raises(QuotaExceededError, match="13h40m40.35s"):
        transport({})
    assert len(calls) == 1 and sleeps == []  # no retries, no waiting


def test_per_minute_429_is_still_retried(settings):
    statuses = iter([429, 200])

    def handler(request):
        if next(statuses) == 200:
            return httpx.Response(200, json=reply("{}"))
        return httpx.Response(429, text="Rate limit reached for requests per minute")

    sleeps: list[float] = []
    transport = HttpTransport(
        settings, client=httpx.Client(transport=httpx.MockTransport(handler)), sleep=sleeps.append
    )
    assert transport({})["choices"]
    assert sleeps == [1.0]


def test_quota_error_is_an_llm_error_and_reaches_the_client_caller(settings):
    from jobmatch.llm import QuotaExceededError

    def boom(payload):
        raise QuotaExceededError("daily request quota exhausted")

    with pytest.raises(LLMError):
        LLMClient(settings, boom).complete(MSGS, Verdict)
    assert not list(settings.cache_dir.rglob("*.json"))  # nothing cached for a failed call


def test_rate_limiter_spaces_requests_by_the_configured_rpm(settings):
    from dataclasses import replace

    sleeps: list[float] = []
    t = {"now": 100.0}
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, json=reply("{}"))

    transport = HttpTransport(
        replace(settings, rpm=30),  # one request every 2 seconds
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=sleeps.append, clock=lambda: t["now"],
    )
    for _ in range(3):
        transport({})
    # The clock is frozen, so each request must wait for the slot reserved after the previous one.
    assert sleeps == [2.0, 4.0] and len(calls) == 3


def test_rate_limiter_does_not_wait_when_requests_are_already_slow_enough(settings):
    from dataclasses import replace

    sleeps: list[float] = []
    t = {"now": 0.0}
    transport = HttpTransport(
        replace(settings, rpm=60),
        client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=reply("{}")))),
        sleep=sleeps.append, clock=lambda: t["now"],
    )
    for _ in range(3):
        transport({})
        t["now"] += 5.0  # slower than 1 request per second
    assert sleeps == []


def test_no_rate_limit_by_default(settings):
    sleeps: list[float] = []
    transport = HttpTransport(
        settings,
        client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=reply("{}")))),
        sleep=sleeps.append,
    )
    for _ in range(5):
        transport({})
    assert sleeps == []


def test_judge_rate_limit_falls_back_to_the_general_one():
    from jobmatch.config import Settings

    assert Settings(rpm=20).for_judge().rpm == 20
    assert Settings(rpm=20, judge_rpm=12).for_judge().rpm == 12
    assert Settings(rpm=20, judge_rpm=12).rpm == 20


def test_format_instruction_keeps_a_single_system_message():
    from jobmatch.llm import _with_instruction

    out = _with_instruction([{"role": "system", "content": "RULES"}, {"role": "user", "content": "q"}],
                            "FORMAT")
    assert [m["role"] for m in out] == ["system", "user"]
    assert out[0]["content"] == "RULES\n\nFORMAT"
    only_user = _with_instruction([{"role": "user", "content": "q"}], "FORMAT")
    assert [m["role"] for m in only_user] == ["system", "user"]
