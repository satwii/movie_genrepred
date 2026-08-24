from __future__ import annotations

import ast
import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Iterable

import pandas as pd

YEAR_RE = re.compile(r"\b(?:18|19|20)\d{2}\b")
PUNCT_RE = re.compile(r"[^\w\s]")
SPACE_RE = re.compile(r"\s+")


def normalize_text(value: object, remove_year: bool = False) -> str:
    text = "" if pd.isna(value) else str(value)
    text = unicodedata.normalize("NFKC", text).casefold()
    if remove_year:
        text = YEAR_RE.sub(" ", text)
    text = PUNCT_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


def parse_genres(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    if pd.isna(value):
        return []
    text = str(value).strip()
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except (ValueError, SyntaxError):
        pass
    return [x.strip() for x in text.split("|") if x.strip()]


def structured_text(row: pd.Series) -> str:
    title = "" if pd.isna(row.get("title")) else str(row.get("title"))
    overview = "[NO_OVERVIEW]" if pd.isna(row.get("overview")) or not str(row.get("overview")).strip() else str(row.get("overview"))
    tagline = "[NO_TAGLINE]" if pd.isna(row.get("tagline")) or not str(row.get("tagline")).strip() else str(row.get("tagline"))
    return f"Title: {title}. Overview: {overview}. Tagline: {tagline}."


class DisjointSet:
    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left, right = self.find(left), self.find(right)
        if left == right:
            return
        if self.rank[left] < self.rank[right]:
            left, right = right, left
        self.parent[right] = left
        if self.rank[left] == self.rank[right]:
            self.rank[left] += 1


def duplicate_group_ids(df: pd.DataFrame) -> pd.Series:
    """Group exact normalized-title or normalized-overview duplicates transitively."""
    dsu = DisjointSet(len(df))
    for column, remove_year in (("title", True), ("overview", False)):
        seen: dict[str, int] = {}
        for idx, value in enumerate(df[column].tolist()):
            norm = normalize_text(value, remove_year=remove_year)
            if not norm:
                continue
            if norm in seen:
                dsu.union(idx, seen[norm])
            else:
                seen[norm] = idx
    roots = [dsu.find(i) for i in range(len(df))]
    members: dict[int, list[int]] = defaultdict(list)
    for idx, root in enumerate(roots):
        members[root].append(idx)
    group_map = {}
    for indices in members.values():
        stable = "|".join(str(df.iloc[i]["id"]) for i in sorted(indices))
        group_id = hashlib.sha1(stable.encode("utf-8")).hexdigest()[:12]
        for i in indices:
            group_map[i] = group_id
    return pd.Series([group_map[i] for i in range(len(df))], index=df.index, name="duplicate_group")


def genre_vocabulary(values: Iterable[object]) -> list[str]:
    return sorted({genre for value in values for genre in parse_genres(value)})


def label_counts(values: Iterable[object]) -> Counter:
    result = Counter()
    for value in values:
        result.update(parse_genres(value))
    return result

