"""Step 4 (CHECK), part A: exact checks. Fixed rules - fast, free, identical every time."""
import re
import unicodedata

CHECK_TYPES = {"contains", "not_contains", "regex", "not_regex"}


def normalize(text: str) -> str:
    """Models emit non-breaking spaces/hyphens and curly quotes that look identical but break matching."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)
    return re.sub(r"\s+", " ", text).strip()


class CheckError(Exception):
    """The check itself is broken (e.g. invalid regex). Reported as ERROR, not FAIL."""


def run_check(check: dict, answer: str):
    """Returns (passed: bool, reason: str)."""
    t, value = check.get("type"), check.get("value", "")
    answer = normalize(answer)
    if t not in CHECK_TYPES:
        raise CheckError(f"unknown check type {t!r}")
    if t in ("contains", "not_contains"):
        found = value.lower() in answer.lower()
        ok = found if t == "contains" else not found
        return ok, f"{t} {value!r}: {'ok' if ok else ('missing' if t == 'contains' else 'found but forbidden')}"
    try:
        found = re.search(value, answer, re.IGNORECASE) is not None
    except re.error as e:
        raise CheckError(f"invalid regex {value!r}: {e}")
    ok = found if t == "regex" else not found
    return ok, f"{t} /{value}/: {'ok' if ok else ('no match' if t == 'regex' else 'matched but forbidden')}"


def validate_checks(tests):
    """Fail fast: compile every regex before spending any API calls."""
    problems = []
    for tc in tests:
        for c in tc.get("checks", []):
            if c.get("type") not in CHECK_TYPES:
                problems.append(f"{tc['id']}: unknown check type {c.get('type')!r}")
            elif c["type"].endswith("regex"):
                try:
                    re.compile(c["value"])
                except re.error as e:
                    problems.append(f"{tc['id']}: invalid regex {c['value']!r}: {e}")
    return problems