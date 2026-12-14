"""Text cleaning applied to the stories when they are loaded. The downloaded dataset is
not modified."""


def drop_repeated_lines(story: str) -> str:
    """Removes every later copy of a line that already appeared in the story, ignoring
    case and spacing. Blank lines are kept, so paragraph breaks stay where they were."""
    seen: set[str] = set()
    kept = []
    for line in story.split("\n"):
        key = " ".join(line.split()).casefold()
        if key and key in seen:
            continue
        seen.add(key)
        kept.append(line)
    return "\n".join(kept)
