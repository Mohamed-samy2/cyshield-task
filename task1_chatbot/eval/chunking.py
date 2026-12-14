"""Splits stories into the chunks that are embedded and stored. To change the strategy,
replace `chunk_story`; `build_chunks` and the rest of the pipeline stay the same."""

import re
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


# "Chapter 1: ...", "Part II", "Act 3 - ...", "Prologue", "Epilogue: ..." on their own line.
HEADING = re.compile(
    r"^[#*\s]*((chapter|part|act|section)\s+(\d+|[ivxlc]+|one|two|three|four|five|six|seven|eight"
    r"|nine|ten)\b|prologue\b|epilogue\b|interlude\b)",
    re.IGNORECASE,
)
MAX_HEADING_WORDS = 14


def split_sections(story: str) -> list[tuple[str, str]]:
    """(heading, text) for each chapter. Text before the first heading has no heading. A
    heading with no text of its own ("Act I" just above "Chapter 1") joins the next one."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in (raw.strip() for raw in story.split("\n")):
        if not line:
            continue
        if HEADING.match(line) and len(line.split()) <= MAX_HEADING_WORDS:
            heading, body = sections[-1]
            if heading and not body:
                sections[-1] = (f"{heading} / {line.strip('#* ')}", body)
            else:
                sections.append((line.strip("#* "), []))
        else:
            sections[-1][1].append(line)
    return [(heading, "\n".join(body)) for heading, body in sections if body]


def section_chunks(story: str, count_tokens: Callable[[str], int]) -> list[tuple[str, str]]:
    """Strategy "section". Lines are chunked as in "merge", never across two chapters,
    and each chunk carries the heading of its chapter."""
    return [
        (heading, chunk)
        for heading, text in split_sections(story)
        for chunk in merge_lines(text, count_tokens)
    ]


def chunk_story(story: str, count_tokens: Callable[[str], int]) -> list[tuple[str, str]]:
    """(heading, text) of each chunk, using the strategy set in CHUNK_STRATEGY. Only
    "section" sets a heading."""
    if CHUNK_STRATEGY == "section":
        return section_chunks(story, count_tokens)
    if CHUNK_STRATEGY == "merge":
        chunks = merge_lines(story, count_tokens)
    elif CHUNK_STRATEGY == "group":
        chunks = group_lines(story)
    elif CHUNK_STRATEGY == "recursive":
        chunks = recursive_split(story)
    else:
        raise ValueError(f"unknown CHUNK_STRATEGY: {CHUNK_STRATEGY}")
    return [("", chunk) for chunk in chunks]


def embedding_text(row: dict) -> str:
    """What is embedded, indexed for BM25 and reranked: the chunk with its title, genre
    and, if it has one, chapter heading."""
    section = f"{row['section']}\n" if row.get("section") else ""
    return f"Title: {row['title']}\nGenre: {row['genre']}\n{section}{row['text']}"


def build_chunks(df: pd.DataFrame, count_tokens: Callable[[str], int]) -> list[dict]:
    """One payload dict per chunk, in the shape the store keeps."""
    return [
        {
            "story_id": int(story.id),
            "title": story.title,
            "title_norm": normalize(story.title),
            "genre": story.genre,
            "chunk_idx": idx,
            "section": section,
            "text": text,
        }
        for story in df.itertuples()
        for idx, (section, text) in enumerate(chunk_story(story.story, count_tokens))
    ]
