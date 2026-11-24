import asyncio

import pytest

from agentreplay.context import Recorder, active, beneath, is_beneath, use


async def _read_is_beneath() -> bool:
    return is_beneath()


def test_active_is_none_outside_any_context():
    assert active() is None


def test_use_sets_and_restores_the_active_recorder(tmp_path):
    rec = Recorder.record_to(tmp_path / "r.journal")
    with use(rec):
        assert active() is rec
    assert active() is None
    rec.close()


@pytest.mark.asyncio
async def test_concurrent_tasks_see_their_own_recorder(tmp_path):
    a, b = Recorder.record_to(tmp_path / "a"), Recorder.record_to(tmp_path / "b")

    async def observe(rec):
        with use(rec):
            await asyncio.sleep(0)
            return active()

    assert await asyncio.gather(observe(a), observe(b)) == [a, b]
    a.close()
    b.close()


@pytest.mark.asyncio
async def test_beneath_is_scoped_and_inherited_by_child_tasks():
    assert not is_beneath()
    with beneath():
        assert await asyncio.create_task(_read_is_beneath())  # anyio happy-eyeballs spawns tasks
    assert not is_beneath()


def test_replay_from_reads_the_journal_and_blobs_that_record_to_wrote(tmp_path):
    path = tmp_path / "run.journal"
    rec = Recorder.record_to(path)
    ref = rec.blobs.put(b"recorded response")
    rec.close()

    replay = Recorder.replay_from(path)
    assert (replay.mode, replay.blobs.get(ref), replay.journal.events()) == ("replay", b"recorded response", [])
    replay.close()
