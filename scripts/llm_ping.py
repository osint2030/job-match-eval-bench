"""Round-trip check for the configured LLM provider. Run twice: the second call hits the cache."""

from pydantic import BaseModel

from jobmatch.config import load_settings
from jobmatch.llm import LLMClient


class Pong(BaseModel):
    answer: str


def main() -> None:
    client = LLMClient(load_settings())
    c = client.complete_with_usage(
        [{"role": "user", "content": 'Reply with {"answer": "pong"}.'}], Pong
    )
    print(
        f"{c.parsed.answer!r} cached={c.cached} tokens={c.prompt_tokens}+{c.completion_tokens} "
        f"latency={c.latency_s:.2f}s"
    )


if __name__ == "__main__":
    main()
