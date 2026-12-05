"""Title-mention graph: which corpus titles a piece of text mentions, and the reverse (inlink) index.

A title is turned into lookup keys (lowercased word tokens). A text "mentions" a paragraph when a run of
1..MAX_N consecutive words in the text equals one of that paragraph's keys. Three key kinds:
full  - the whole title                       "Monroe County, Florida" -> "monroe county florida"
base  - the title without a trailing "(...)"  "Hurricane (band)"       -> "hurricane"
comma - that, cut at the first comma          "Tilba, New South Wales" -> "tilba"
"""
import html
import re
from collections import defaultdict

import numpy as np
from bm25s.stopwords import STOPWORDS_EN
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

WORD = re.compile(r"\w+")
BRACKETS = re.compile(r"\s*\([^)]*\)\s*$")
MAX_N = 8                                            # longest key, in words
KINDS = ("full", "base", "comma")
# A one-word key must not be a common word: "he" (from "He, She and It") or "first" (from "First (song)")
# would link almost every paragraph. BM25's list + scikit-learn's 318 English stopwords.
SINGLE_WORD_STOP = set(STOPWORDS_EN) | set(ENGLISH_STOP_WORDS)


def norm_tokens(s):
    """Lowercase word tokens after unescaping HTML and turning non-breaking spaces into spaces.
    Used for titles AND paragraph text, so both sides are cut the same way
    ("Monroe County, Florida" -> ["monroe", "county", "florida"])."""
    return WORD.findall(html.unescape(s).replace("\xa0", " ").lower())


def useful(key):
    """Keep a key unless it would link almost everything: empty, longer than MAX_N words,
    or a single word that is a stopword, only digits (years) or one character ("s" from "Dorst's")."""
    toks = key.split()
    if not toks or len(toks) > MAX_N:
        return False
    if len(toks) == 1:
        w = toks[0]
        if len(w) < 2 or w.isdigit() or w in SINGLE_WORD_STOP:
            return False
    return True


def title_keys(title):
    """{"full", "base", "comma"} -> key or None for one title (None = no such key, or not useful).
    A title with no word outside its brackets ("$ (film)", "÷ (album)") gets no keys at all:
    its tokens would be just "film" / "album"."""
    stripped = BRACKETS.sub("", title)
    if not norm_tokens(stripped):
        return dict.fromkeys(KINDS)
    full = " ".join(norm_tokens(title))
    base = " ".join(norm_tokens(stripped)) if stripped != title else None
    comma = " ".join(norm_tokens(stripped.split(",")[0])) if "," in stripped else None
    keys = {"full": full, "base": base, "comma": comma}
    return {kind: (k if k and useful(k) else None) for kind, k in keys.items()}


def build_key_index(titles, values):
    """{kind: {key: set of values}}; values are whatever identifies a paragraph (pid or row number)."""
    index = {kind: defaultdict(set) for kind in KINDS}
    for title, value in zip(titles, values):
        for kind, key in title_keys(title).items():
            if key:
                index[kind][key].add(value)
    return {kind: dict(d) for kind, d in index.items()}


def find_mentions(text, key_index, kinds=KINDS):
    """{kind: set of values} whose key appears in the text as a run of 1..MAX_N consecutive words."""
    toks = norm_tokens(text)
    found = {kind: set() for kind in kinds}
    for i in range(len(toks)):
        for n in range(1, min(MAX_N, len(toks) - i) + 1):
            key = " ".join(toks[i:i + n])
            for kind in kinds:
                hit = key_index[kind].get(key)
                if hit:
                    found[kind] |= hit
    return found


def mentioned(text, key_index, kinds=KINDS):
    """All values whose key appears in the text (the union over kinds)."""
    return set().union(*find_mentions(text, key_index, kinds).values())


# ==== reverse (inlink) index over row numbers ====
def build_inlinks(src, dst, n):
    """Links (src -> dst, row numbers) to a reverse index: inlinks of j = src_sorted[offsets[j]:offsets[j + 1]]."""
    order = np.argsort(dst, kind="stable")
    src_sorted = src[order]
    offsets = np.searchsorted(dst[order], np.arange(n + 1)).astype(np.int64)
    return src_sorted, offsets


def inlinks(j, src_sorted, offsets):
    """Row numbers of the paragraphs whose text mentions paragraph j's title."""
    return src_sorted[offsets[j]:offsets[j + 1]]
