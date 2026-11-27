"""Helper Persian translations of the texts shown on the labelling page.

These are an aid for reading only. They are stored in their own file, keyed by a hash of the
English text, and never touch the labelling sheet, the human scores, or anything the LLM judge
sees: scoring is always about the original English texts.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from jobmatch.llm import LLMError
from jobmatch.parallel import pmap

TRANSLATE_SYSTEM_PROMPT = """\
You translate English job-search texts (a search query, a resume summary or a job posting) into
Persian (Farsi) for a reader who knows some English technical terms but reads Persian more easily.

Rules:
- Translate faithfully. Do not add, remove, explain or soften anything.
- Keep tool, framework, product and language names, acronyms and code terms (for example Django,
  Celery, Kubernetes, SQL, REST, API) in Latin script exactly as written.
- Keep the line structure of the text. Translate labels such as "Required skills:" too.
- Reply with a JSON object with one field, "text", holding the Persian translation.
"""


KEYWORD_QUERY_MAX_WORDS = 12


class Translation(BaseModel):
    text: str


class TranslatorLLM(Protocol):
    def complete(self, messages: list[dict], schema: type, temperature: float = 0.0): ...


def text_key(text: str) -> str:
    return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()[:16]


def looks_persian(text: str, min_share: float = 0.4) -> bool:
    """True if enough of the letters are in the Arabic script (tool names stay in Latin script)."""
    persian = sum("\u0600" <= c <= "\u06ff" and c.isalpha() for c in text)
    latin = sum(c.isascii() and c.isalpha() for c in text)
    return persian > 0 and persian / (persian + latin) >= min_share


def load_translations(path: Path | str | None) -> dict[str, str]:
    if not path or not Path(path).exists():
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_translations(path: Path | str, translations: dict[str, str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(translations, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)  # atomic: the labelling page may be reading this file


def translate_text(llm: TranslatorLLM, text: str) -> str:
    messages = [
        {"role": "system", "content": TRANSLATE_SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    # Some replies just echo the English text; retry at a higher temperature (a new cache key).
    for temperature in (0.0, 0.5, 0.9):
        result = llm.complete(messages, Translation, temperature=temperature).text.strip()
        # A short keyword query made only of tool names and job titles legitimately stays in Latin
        # script (the rules say to keep those as written), so only longer texts must be Persian.
        if looks_persian(result) or len(text.split()) <= KEYWORD_QUERY_MAX_WORDS:
            return result
    raise LLMError("the reply is not a Persian translation (model echoed the English text?)")


def translate_missing(
    llm: TranslatorLLM,
    texts: Sequence[str],
    existing: dict[str, str] | None = None,
    workers: int = 1,
) -> tuple[dict[str, str], list[LLMError]]:
    """Translate every text that has no translation yet.

    Returns (all translations, errors). A failure on one text (for example a quota stop) does not
    discard the others, so the caller can save the partial result and resume later.
    """
    merged = dict(existing or {})
    todo = list(dict.fromkeys(t for t in texts if text_key(t) not in merged))

    def one(text: str) -> tuple[str, str | LLMError]:
        try:
            return text, translate_text(llm, text)
        except LLMError as e:
            return text, e

    errors: list[LLMError] = []
    for text, result in pmap(one, todo, workers):
        if isinstance(result, LLMError):
            errors.append(result)
        else:
            merged[text_key(text)] = result
    return merged, errors
