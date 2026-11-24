import sqlite3

import pytest

from agentreplay.events import Chunk, ErrorInfo, Event
from agentreplay.journal import JOURNAL_VERSION, Journal, UnsupportedJournalVersion


def event_fixture(**overrides) -> Event:
    fields = dict(
        seq=0,
        arrival_index=0,
        completion_index=1,
        call_id="agent.py:12#0",
        kind="LLM",
        outcome="ok",
        request_hash="a" * 64,
        request_blob="b" * 64,
        response_blob="c" * 64,
        error=None,
        chunks=(Chunk(delta_us=0, blob="d" * 64), Chunk(delta_us=1500, blob="e" * 64)),
        terminated_early=False,
        started_at=1700000000.25,
        ended_at=1700000001.5,
        task_id="Task-1",
        parent_task_id=None,
        provenance="transport",
    )
    fields.update(overrides)
    return Event(**fields)


def write_journal_with_version(tmp_path, version: int):
    path = tmp_path / "future.journal"
    Journal.create(path)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE meta SET journal_version = ?", (version,))
    return path


def test_append_and_read_round_trips_all_fields(tmp_path):
    j = Journal.create(tmp_path / "run.journal")
    j.append(event_fixture(kind="LLM", outcome="ok", arrival_index=0, completion_index=1, provenance="wrap"))
    assert j.events()[0] == event_fixture(kind="LLM", outcome="ok", arrival_index=0, completion_index=1, provenance="wrap")


def test_exception_outcome_round_trips_error_info(tmp_path):
    j = Journal.create(tmp_path / "run.journal")
    err = ErrorInfo(type="APIStatusError", message="rate limited", status=429, headers={"retry-after": "2"})
    j.append(event_fixture(outcome="exception", error=err, response_blob=None))
    assert j.events()[0].error == err


def test_new_journal_stamps_current_version(tmp_path):
    assert Journal.create(tmp_path / "run.journal").version == JOURNAL_VERSION


def test_unknown_version_is_refused(tmp_path):  # Review Focus
    path = write_journal_with_version(tmp_path, JOURNAL_VERSION + 1)
    with pytest.raises(UnsupportedJournalVersion, match=str(JOURNAL_VERSION + 1)):
        Journal.open(path)


def test_events_survive_reopening_in_append_order(tmp_path):
    # append-only and durable per append: a crashed run stays replayable up to the crash (spec §6.2)
    path = tmp_path / "run.journal"
    j = Journal.create(path)
    j.append(event_fixture(seq=0))
    j.append(event_fixture(seq=1, kind="TIME", chunks=None))
    assert [e.seq for e in Journal.open(path).events()] == [0, 1]


def test_open_refuses_a_missing_file_instead_of_creating_an_empty_journal(tmp_path):
    with pytest.raises(FileNotFoundError):
        Journal.open(tmp_path / "typo.journal")
    assert not (tmp_path / "typo.journal").exists()


def test_create_refuses_to_overwrite_an_existing_recording(tmp_path):
    path = tmp_path / "run.journal"
    Journal.create(path).append(event_fixture())
    with pytest.raises(FileExistsError):
        Journal.create(path)
    assert len(Journal.open(path).events()) == 1
