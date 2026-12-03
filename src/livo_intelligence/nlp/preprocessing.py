"""English and Hinglish Review cleaning and clause-level Snippet splitting."""

import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

_SENTENCE_BOUNDARY_RE = re.compile(r"[.!?;।\n]+")
_STRONG_CONNECTOR_RE = re.compile(
    r"(?:\s*,\s*|\s+)\b(?:but|however|although|yet|though|lekin|magar|halanki|halaanki)\b(?:\s*,\s*|\s+)",
    re.IGNORECASE,
)
_AMBIGUOUS_PAR_RE = re.compile(r"(?:\s*,\s*|\s+)\bpar\b(?:\s*,\s*|\s+)", re.IGNORECASE)
_ALNUM_RE = re.compile(r"[A-Za-z0-9\u0900-\u097F]")
_WHITESPACE_RE = re.compile(r"\s+")


class ReviewInput(BaseModel):
    """Minimal Review fields required by preprocessing and clustering."""

    review_id: str = Field(min_length=1)
    hotel_id: str = Field(min_length=1)
    rating: int = Field(ge=1, le=5)
    content: str


class Snippet(BaseModel):
    """Single-aspect clause extracted from a Review."""

    snippet_id: str = Field(min_length=1)
    review_id: str = Field(min_length=1)
    hotel_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    rating: int = Field(ge=1, le=5)


def _clean_fragment(fragment: str) -> str:
    cleaned = _WHITESPACE_RE.sub(" ", fragment).strip(" \t\r\n,;:-")
    return cleaned


def _word_count(text: str) -> int:
    return len([w for w in text.split(" ") if _ALNUM_RE.search(w)])


def _split_on_par_safely(clause: str) -> list[str]:
    """Split on Hinglish 'par' only when both sides look like multi-word clauses."""
    parts = _AMBIGUOUS_PAR_RE.split(clause)
    if len(parts) <= 1:
        return [clause]

    merged: list[str] = []
    buffer = _clean_fragment(parts[0])
    for nxt_raw in parts[1:]:
        nxt = _clean_fragment(nxt_raw)
        if _word_count(buffer) >= 2 and _word_count(nxt) >= 2:
            merged.append(buffer)
            buffer = nxt
        else:
            buffer = f"{buffer} par {nxt}".strip()
    if buffer:
        merged.append(buffer)
    return merged


def split_review_into_snippets(review: ReviewInput) -> list[Snippet]:
    """Clean a Review and split it into English/Hinglish single-aspect Snippets."""
    normalized = _WHITESPACE_RE.sub(" ", review.content).strip()
    if not normalized:
        return []

    raw_clauses: list[str] = []
    for sentence in _SENTENCE_BOUNDARY_RE.split(normalized):
        sentence_clean = _clean_fragment(sentence)
        if not sentence_clean:
            continue
        for strong_part in _STRONG_CONNECTOR_RE.split(sentence_clean):
            part_clean = _clean_fragment(strong_part)
            if not part_clean:
                continue
            raw_clauses.extend(_split_on_par_safely(part_clean))

    snippets: list[Snippet] = []
    for clause in raw_clauses:
        cleaned = _clean_fragment(clause)
        if len(_ALNUM_RE.findall(cleaned)) < 3:
            continue
        snippets.append(
            Snippet(
                snippet_id=f"{review.review_id}#s{len(snippets)}",
                review_id=review.review_id,
                hotel_id=review.hotel_id,
                text=cleaned,
                rating=review.rating,
            )
        )
    return snippets


def preprocess_reviews(reviews: Sequence[ReviewInput]) -> list[Snippet]:
    """Extract deterministic Snippets across a collection of Reviews."""
    all_snippets: list[Snippet] = []
    for review in reviews:
        all_snippets.extend(split_review_into_snippets(review))
    return all_snippets
