import os
import random
import secrets
import sys
import types
import uuid
import warnings
from random import randint as early_randint
from random import random as early_random  # openai's retry jitter uses `from random import random`
from uuid import uuid4 as early_uuid4  # import-time binding, as libraries do

import httpx2
import pytest

from agentreplay.clock import install_clock, uninstall_clock
from agentreplay.context import Recorder, use
from agentreplay.divergence import ReplayMiss
from agentreplay.entropy import IncompleteRecording, install_entropy, uninstall_entropy
from agentreplay.transport import install, uninstall

URL = "https://files.example/upload"


@pytest.fixture
def journal(tmp_path):
    return tmp_path / "run.journal"


@pytest.fixture
def patched():
    install()
    yield
    uninstall_entropy()
    uninstall()


def run_recorded(journal, agent):
    rec = Recorder.record_to(journal)
    install_entropy(rec)
    try:
        with use(rec):
            return agent(), rec
    finally:
        uninstall_entropy()
        rec.close()


def run_replayed(journal, agent):
    rec = Recorder.replay_from(journal)
    install_entropy(rec)
    try:
        with use(rec):
            result = agent()
        return result, rec.report(), rec
    finally:
        uninstall_entropy()
        rec.close()


def test_early_bound_uuid4_is_replayed_identically(patched, journal):
    recorded, _ = run_recorded(journal, lambda: (early_uuid4(), uuid.uuid4()))
    replayed, report, _ = run_replayed(journal, lambda: (early_uuid4(), uuid.uuid4()))
    assert (replayed, report.unconsumed) == (recorded, [])


def test_module_level_random_and_randint_replay_identically(patched, journal):
    def draws():
        return [early_random(), early_randint(0, 10**9), random.choice("abcdefgh"), random.random()]

    recorded, _ = run_recorded(journal, draws)
    replayed, report, _ = run_replayed(journal, draws)
    assert (replayed, report.unconsumed) == (recorded, [])


def test_secrets_replays_identically(patched, journal):
    recorded, _ = run_recorded(journal, lambda: (secrets.token_hex(8), os.urandom(4)))  # secrets -> random._urandom
    replayed, report, _ = run_replayed(journal, lambda: (secrets.token_hex(8), os.urandom(4)))
    assert (replayed, report.unconsumed) == (recorded, [])


def test_global_rng_state_is_restored_after_uninstall(patched, journal):
    random.seed(1234)
    expected = random.Random(1234).random()
    run_recorded(journal, lambda: None)
    assert random.random() == expected  # recording left the user's RNG where it was


def test_unseeded_private_random_instance_is_flagged_as_a_hole(patched, journal):
    _, rec = run_recorded(journal, lambda: random.Random().random())
    assert [h.source for h in rec.holes] == ["random.Random(seed=None)"]
    assert "test_entropy.py" in rec.holes[0].call_site


def test_replaying_a_journal_with_holes_warns_naming_the_source(patched, journal):
    run_recorded(journal, lambda: random.Random().random())
    # the warning comes from the journal, at install, before the agent runs (here it never makes the instance)
    with pytest.warns(IncompleteRecording, match=r"random\.Random\(seed=None\)"):
        _, report, rec = run_replayed(journal, lambda: None)
    assert ([h.source for h in rec.holes], report.unconsumed) == (["random.Random(seed=None)"], [])


def test_a_complete_recording_replays_without_warnings(patched, journal):
    run_recorded(journal, lambda: uuid.uuid4())
    with warnings.catch_warnings():
        warnings.simplefilter("error", IncompleteRecording)
        run_replayed(journal, lambda: uuid.uuid4())


def test_entropy_beneath_a_boundary_is_not_journaled(patched, journal):
    def agent():
        def handler(request):
            os.urandom(16)  # stands in for entropy drawn inside the real HTTP stack
            return httpx2.Response(200)

        with httpx2.Client(transport=httpx2.MockTransport(handler)) as c:
            c.get(URL)

    run_recorded(journal, agent)
    events = _events(journal)
    assert [e.kind for e in events] == ["RAND", "TOOL"]  # only the install-time seed + the request


def test_multipart_upload_replays_with_the_recorded_boundary(patched, journal):
    # httpx draws the multipart boundary from os.urandom while building the request (on replay too); it is
    # part of the body, so it must be recorded or every multipart replay would diverge
    def agent():
        with httpx2.Client(transport=httpx2.MockTransport(lambda r: httpx2.Response(200, text="ok"))) as c:
            return c.post(URL, files={"report": ("r.txt", b"refund 8812")}).text

    run_recorded(journal, agent)
    result, report, _ = run_replayed(journal, agent)
    assert (result, report.divergences, report.unconsumed) == ("ok", [], [])


def test_more_entropy_on_replay_than_recorded_is_a_divergence(patched, journal):
    run_recorded(journal, lambda: os.urandom(4))
    with pytest.raises(ReplayMiss, match="urandom"):
        run_replayed(journal, lambda: (os.urandom(4), os.urandom(4)))


def test_entropy_is_untouched_without_an_active_recorder(patched):
    install_entropy(None)
    assert len({os.urandom(8) for _ in range(3)}) == 3
    uninstall_entropy()


def test_uninstall_restores_the_real_functions(patched):
    real = (os.urandom, random._urandom, random.Random.seed)
    install_entropy(None)
    uninstall_entropy()
    assert (os.urandom, random._urandom, random.Random.seed) == real


def _events(journal):
    from agentreplay.journal import Journal

    with Journal.open(journal) as j:
        return j.events()


# --- review findings ---------------------------------------------------------------------------------


def test_a_hole_and_a_later_read_on_the_same_line_replay(patched, journal):
    # the hole (and the install-time seed) must not use up occurrence numbers that replay will not use
    recorded, _ = run_recorded(journal, lambda: (random.Random().random() and 0, os.urandom(4)))
    with pytest.warns(IncompleteRecording):
        replayed, report, _ = run_replayed(journal, lambda: (random.Random().random() and 0, os.urandom(4)))
    assert (replayed, report.divergences, report.unconsumed) == (recorded, [], [])


def test_reads_made_while_a_module_is_imported_are_not_recorded(patched, journal, tmp_path, monkeypatch):
    # a lazily imported module drawing at import (opentelemetry's create_key -> uuid4) happens only in a cold process
    (tmp_path / "lazy_import_probe.py").write_text("import os, time\nTOKEN = os.urandom(8)\nSTAMP = time.time()\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "lazy_import_probe", raising=False)

    def agent():
        import lazy_import_probe  # noqa: F401  (cold while recording, warm while replaying)

        return os.urandom(4)

    install_clock(None)
    try:
        recorded, _ = run_recorded(journal, agent)
        replayed, report, _ = run_replayed(journal, agent)
    finally:
        uninstall_clock()
    assert (replayed, report.divergences, report.unconsumed) == (recorded, [], [])


def test_global_random_draws_beneath_a_boundary_do_not_shift_later_draws(patched, journal):
    def agent():
        def handler(request):
            random.random()  # e.g. a tool body's retry jitter, which runs only while recording
            return httpx2.Response(200)

        with httpx2.Client(transport=httpx2.MockTransport(handler)) as c:
            c.get(URL)
        return random.random()

    recorded, _ = run_recorded(journal, agent)
    replayed, report, _ = run_replayed(journal, agent)
    assert (replayed, report.divergences) == (recorded, [])


def test_entropy_drawn_by_observability_code_is_not_recorded(patched, journal):
    tracer = types.ModuleType("opentelemetry.agentreplay_probe")
    exec("import uuid\ndef span_id():\n    return uuid.uuid4()\n", tracer.__dict__)

    def agent(tracing):
        if tracing:
            tracer.span_id()  # tracing on while recording, off in CI
        return os.urandom(4)

    recorded, _ = run_recorded(journal, lambda: agent(True))
    replayed, report, _ = run_replayed(journal, lambda: agent(False))
    assert (replayed, report.divergences, report.unconsumed) == (recorded, [], [])


def test_an_entropy_mismatch_names_the_library_not_uuid(patched, journal):
    def library_one():
        return uuid.uuid4()

    def library_two():
        return uuid.uuid4()

    run_recorded(journal, lambda: library_one())
    with pytest.raises(ReplayMiss, match="library_one"):
        run_replayed(journal, lambda: library_two())


def test_user_reseeding_from_the_os_is_flagged_as_a_hole(patched, journal):
    _, rec = run_recorded(journal, lambda: (random.seed(), random.random()))
    assert [h.source for h in rec.holes] == ["random.Random(seed=None)"]


def test_uuid1_replays_identically(patched, journal):
    install_clock(None)
    try:
        recorded, _ = run_recorded(journal, lambda: uuid.uuid1())
        replayed, report, _ = run_replayed(journal, lambda: uuid.uuid1())
    finally:
        uninstall_clock()
    assert (replayed, report.divergences) == (recorded, [])


# --- RNG drift guard ---------------------------------------------------------------------------------


def _drift_agent(extra_draw):
    def agent():
        if extra_draw:
            random.random()  # e.g. OpenTelemetry span ids from the global RNG, only while tracing is on
        with httpx2.Client(transport=httpx2.MockTransport(lambda r: httpx2.Response(200, text="ok"))) as c:
            return c.get(URL).text

    return agent


def test_drawing_the_global_rng_a_different_number_of_times_is_a_named_divergence(patched, journal):
    run_recorded(journal, _drift_agent(extra_draw=True))
    with pytest.raises(ReplayMiss, match="random") as exc:
        run_replayed(journal, _drift_agent(extra_draw=False))
    assert exc.value.divergence.kind == "rng_drift"


def test_the_same_draws_replay_without_drift(patched, journal):
    run_recorded(journal, _drift_agent(extra_draw=True))
    result, report, _ = run_replayed(journal, _drift_agent(extra_draw=True))
    assert (result, report.divergences) == ("ok", [])


def test_no_drift_check_when_the_replay_did_not_seed_the_rng(patched, journal):
    run_recorded(journal, _drift_agent(extra_draw=False))
    rec = Recorder.replay_from(journal)  # replay without entropy capture: the RNG is not the recorded one
    try:
        with use(rec):
            assert _drift_agent(extra_draw=True)() == "ok"
        assert rec.report().divergences == []
    finally:
        rec.close()
