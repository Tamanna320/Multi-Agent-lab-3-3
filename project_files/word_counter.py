"""word_counter.py
===============
Counts word frequencies in a given text string.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Mapping

_WORD_RE = re.compile(r"\b[\w']+\b", re.UNICODE)


def count_words(text: str) -> dict[str, int]:
    """Count the frequency of each word in the input text.

    Parameters
    ----------
    text:
        A string of natural language text.

    Returns
    -------
    dict[str, int]
        Mapping of word to frequency count. Words are deduplicated
        and counted case-insensitively. Punctuation is stripped,
        while apostrophes inside words are preserved.

    Examples
    --------
    >>> count_words("The cat sat on the mat.")
    {'the': 2, 'cat': 1, 'sat': 1, 'on': 1, 'mat': 1}
    >>> count_words("Don't stop.")
    {"don't": 1, 'stop': 1}
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")

    counts: Counter[str] = Counter()
    for match in _WORD_RE.finditer(text):
        word = match.group(0).lower()
        if word:
            counts[word] += 1
    return dict(counts)


def top_n_words(counts: Mapping[str, int], n: int) -> dict[str, int]:
    """Return the n most frequent words from a frequency count dict.

    Parameters
    ----------
    counts:
        Output of count_words().
    n:
        Number of top words to return.

    Returns
    -------
    dict[str, int]
        The n most frequent words, sorted descending by count. Ties
        preserve the input mapping's iteration order.

    Examples
    --------
    >>> top_n_words({'the': 3, 'cat': 2, 'sat': 1}, 2)
    {'the': 3, 'cat': 2}
    """
    if not isinstance(counts, Mapping):
        raise TypeError(f"counts must be a mapping, got {type(counts).__name__}")
    if not isinstance(n, int):
        raise TypeError(f"n must be an int, got {type(n).__name__}")
    if n <= 0 or not counts:
        return {}

    normalized: dict[str, int] = {}
    for word, count in counts.items():
        if not isinstance(word, str):
            raise TypeError(f"counts keys must be str, got {type(word).__name__}")
        if not isinstance(count, int):
            raise TypeError(f"counts values must be int, got {type(count).__name__}")
        if count < 0:
            raise ValueError(f"counts values must be non-negative, got {count}")
        normalized[word] = count

    sorted_words = sorted(normalized.items(), key=lambda item: item[1], reverse=True)
    return dict(sorted_words[:n])