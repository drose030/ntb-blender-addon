"""A project's name as people type it, and the safe form of it for folder and file names."""

from __future__ import annotations

from typing import Any
import re
import unicodedata

MAX_LENGTH = 80
# Names of this form are used unchanged.
PLAIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")
EMPTY = "The project's name is empty. Enter one, for example the name of the place."
UNSEEN = "The project's name holds a line break or another invisible control character. Type it again without it."
# Control characters, lone surrogates, line separators and marks that change the direction of the text.
_REFUSED = re.compile("[\x00-\x1f\x7f-\x9f\u2028\u2029\u202a-\u202e\u2066-\u2069\ud800-\udfff]")
# Letters that lose more than an accent when written in plain Latin.
_LATIN = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue", "ß": "ss", "ẞ": "SS", "æ": "ae", "Æ": "Ae", "œ": "oe",
                        "Œ": "Oe", "ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ð": "d", "Ð": "D", "þ": "th", "Þ": "Th", "ı": "i"})
# Names Windows keeps for devices.
_RESERVED = re.compile(r"(?:con|prn|aux|nul|com[0-9]|lpt[0-9])(?:\..*)?", re.IGNORECASE)


def problem_of(name: str) -> str | None:
    """Why the name is refused; None where it is fine."""
    name = name.strip()
    if _REFUSED.search(name):
        return UNSEEN
    if not any(not character.isspace() and unicodedata.category(character) != "Cf" for character in name):
        return EMPTY
    if len(name) > MAX_LENGTH:
        return f"The project's name has {len(name)} characters; at most {MAX_LENGTH} fit. Shorten it by {len(name) - MAX_LENGTH}."
    return None


def checked_name(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError("The project's name must be a text")
    problem = problem_of(str(value))
    if problem:
        raise ValueError(problem)
    return str(value).strip()


def is_plain(name: str) -> bool:
    return PLAIN.fullmatch(name) is not None


def safe_name(name: Any, fallback: str, length: int = MAX_LENGTH) -> str:
    """Letters, digits, dots, underscores and hyphens only; `fallback` where nothing is left. Two names can give the same."""
    text = unicodedata.normalize("NFKD", unicodedata.normalize("NFC", str(name or "")).translate(_LATIN))
    text = "".join(character for character in text if not unicodedata.category(character).startswith("M"))
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", text).lstrip("-._").rstrip("-.")
    return text[:length].rstrip("-.") or fallback


def unreserved(name: str, prefix: str = "ntb-") -> str:
    return prefix + name if _RESERVED.fullmatch(name) else name
