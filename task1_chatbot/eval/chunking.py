"""Splits stories into the chunks that are embedded and stored. To change the strategy,
replace `chunk_story`; `build_chunks` and the rest of the pipeline stay the same."""

from collections.abc import Callable

import pandas as pd

from config import (
    CHUNK_CHARS,
    CHUNK_OVERLAP,
    CHUNK_STRATEGY,
    LINES_PER_CHUNK,
    MIN_CHUNK_TOKENS,
)


def normalize(text: str) -> str:
    """Case- and spacing-insensitive form, used for exact title and genre lookup."""
    return " ".join(text.split()).casefold()


def merge_lines(
    story: str, count_tokens: Callable[[str], int], min_tokens: int = MIN_CHUNK_TOKENS
) -> list[str]:
    """Strategy "merge". Splits on newlines. Short lines (headings, verse, "The End") are
    joined until a chunk has at least `min_tokens` tokens; a short remainder joins the
    previous chunk. No overlap."""
    chunks, pending = [], []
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


def group_lines(story: str, n: int = LINES_PER_CHUNK) -> list[str]:
    """Strategy "group". Splits on newlines, drops empty lines and joins every `n`
    consecutive lines into one chunk (the last chunk of a story may hold fewer)."""
    lines = [line.strip() for line in story.split("\n") if line.strip()]
    return ["\n".join(lines[i : i + n]) for i in range(0, len(lines), n)]


def recursive_split(story: str) -> list[str]:
    """Strategy "recursive". Tries to split on blank lines, then newlines, then spaces,
    then characters, keeping pieces up to CHUNK_CHARS long with CHUNK_OVERLAP shared
    between neighbours."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_CHARS, chunk_overlap=CHUNK_OVERLAP)
    return splitter.split_text(story)


def chunk_story(story: str, count_tokens: Callable[[str], int]) -> list[str]:
    """The chunks of one story, using the strategy set in CHUNK_STRATEGY."""
    if CHUNK_STRATEGY == "merge":
        return merge_lines(story, count_tokens)
    if CHUNK_STRATEGY == "group":
        return group_lines(story)
    if CHUNK_STRATEGY == "recursive":
        return recursive_split(story)
    raise ValueError(f"unknown CHUNK_STRATEGY: {CHUNK_STRATEGY}")


def embedding_text(row: dict) -> str:
    """What is embedded and indexed for BM25: the chunk with its title and genre."""
    return f"Title: {row['title']}\nGenre: {row['genre']}\n{row['text']}"


def build_chunks(df: pd.DataFrame, count_tokens: Callable[[str], int]) -> list[dict]:
    """One payload dict per chunk, in the shape the store keeps."""
    return [
        {
            "story_id": int(story.id),
            "title": story.title,
            "title_norm": normalize(story.title),
            "genre": story.genre,
            "chunk_idx": idx,
            "text": text,
        }
        for story in df.itertuples()
        for idx, text in enumerate(chunk_story(story.story, count_tokens))
    ]
