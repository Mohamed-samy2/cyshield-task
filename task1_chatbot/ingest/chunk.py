"""Newline chunking with cleanup of short lines (headings, verse, "The End")."""

from collections.abc import Callable

MIN_TOKENS = 30


def chunk_story(
    story: str, count_tokens: Callable[[str], int], min_tokens: int = MIN_TOKENS
) -> list[str]:
    """Split on newlines. Short lines are carried forward until a chunk reaches
    `min_tokens`; a short remainder at the end joins the previous chunk."""
    chunks: list[str] = []
    pending: list[str] = []
    for line in (raw.strip() for raw in story.split("\n")):
        if not line:
            continue
        pending.append(line)
        candidate = "\n".join(pending)
        if count_tokens(candidate) >= min_tokens:
            chunks.append(candidate)
            pending = []
    if pending:
        rest = "\n".join(pending)
        if chunks:
            chunks[-1] = f"{chunks[-1]}\n{rest}"
        else:
            chunks.append(rest)
    return chunks


def embed_text(title: str, genre: str, chunk: str) -> str:
    """Text that gets embedded and keyword-indexed: keeps each chunk tied to its story."""
    return f"Title: {title}\nGenre: {genre}\n{chunk}"


def normalize_title(title: str) -> str:
    """Case- and spacing-insensitive form used for exact title lookup."""
    return " ".join(title.split()).casefold()
