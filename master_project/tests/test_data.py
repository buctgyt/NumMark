import numpy as np

from watermark.data import temporal_blocks, week_pairs


def test_block_rule_merges_short_tail():
    blocks = temporal_blocks(1670, 52, 26)
    assert len(blocks) == 32
    assert [len(block) for block in blocks[:-1]] == [52] * 31
    assert len(blocks[-1]) == 58
    assert sum(map(len, blocks)) == 1670
    assert len(week_pairs(blocks[-1])) == 29


def test_partial_block_at_least_26_stands_alone():
    blocks = temporal_blocks(52 + 26, 52, 26)
    assert [len(block) for block in blocks] == [52, 26]

