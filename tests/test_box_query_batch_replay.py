"""CPU-only shard/merge invariants for read-only historical replay."""
import runpy
from pathlib import Path
import pytest

api = runpy.run_path(str(Path(__file__).parents[1]/"tools/probe_box_query_batch_replay.py"))


def test_historical_rank_groups_and_full_coverage():
    shards = [api["rank_indices"](2040, r) for r in range(3)]
    assert shards[0][:4] == [0, 3, 6, 9]
    assert shards[1][:4] == [1, 4, 7, 10]
    assert shards[2][:4] == [2, 5, 8, 11]
    assert all(len(s) == 680 and len(s) % 4 == 0 for s in shards)
    assert sorted(i for s in shards for i in s) == list(range(2040))
    merged = api["merge_records"]([[dict(index=i, sample_id=i+100) for i in s] for s in shards], 2040)
    assert [r["sample_id"] for r in merged] == list(range(100, 2140))


@pytest.mark.parametrize("count,rank", [(2040, -1), (2040, 3), (2041, 0), (10, 0)])
def test_incompatible_padding_or_rank_rejected(count, rank):
    with pytest.raises(RuntimeError, match="historical ranks"):
        api["rank_indices"](count, rank)


@pytest.mark.parametrize("shards", [
    [[dict(index=0)], [dict(index=1)]],
    [[dict(index=0)], [dict(index=1)], [dict(index=1)]],
    [[dict(index=0)], [dict(index=1)], [dict(index=3)]],
])
def test_missing_duplicate_or_wrong_index_rejected(shards):
    with pytest.raises(RuntimeError, match="duplicate/missing"):
        api["merge_records"](shards, 3)
