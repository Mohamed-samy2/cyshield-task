from chatbot.search import Chunk, group_by_story


def chunk(story_id, chunk_idx):
    return Chunk(story_id, "", "", chunk_idx, "")


def test_groups_chunks_by_story_in_score_order():
    scored = [
        (0.2, chunk(3, 0)),
        (0.9, chunk(2, 4)),
        (0.5, chunk(1, 0)),
        (0.8, chunk(2, 1)),
        (0.7, chunk(2, 2)),
        (0.6, chunk(2, 3)),
        (0.5, chunk(0, 7)),
    ]
    ids = [[(c.story_id, c.chunk_idx) for c in g] for g in group_by_story(scored, 3)]
    assert ids == [[(2, 4), (2, 1), (2, 2)], [(0, 7)], [(1, 0)]]
