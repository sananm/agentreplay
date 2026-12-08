import asyncio
import json
import random
import socket
import sys
import time
import uuid

import anthropic
import httpx2
import pytest

import agentreplay
from agentreplay import EgressBlocked, ReplayMiss, SessionActive, record, replay
from agentreplay.context import Recorder, active, use
from agentreplay.journal import Journal

URL = "https://api.openai.com/v1/chat/completions"
_REAL = (socket.getaddrinfo, time.time, random.Random.seed)


class Network:
    def __init__(self):
        self.hits = 0

    def __call__(self, request):
        self.hits += 1
        return httpx2.Response(200, json={"echo": json.loads(request.content)})


async def agent(network):
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(network)) as c:
        prompt = {"at": time.time(), "id": str(uuid.uuid4()), "jitter": random.random()}
        return (await c.post(URL, json=prompt)).json()


@pytest.mark.asyncio
async def test_record_then_replay_round_trips_a_whole_run(tmp_path):
    path = tmp_path / "run.journal"
    with record(path):
        recorded = await agent(Network())
    network = Network()
    with replay(path) as rec:
        replayed = await agent(network)
    assert replayed == recorded and network.hits == 0
    report = rec.report()  # still readable after the session closed the journal
    assert report.divergences == [] and report.unconsumed == []
    assert (socket.getaddrinfo, time.time, random.Random.seed) == _REAL


def test_record_creates_missing_parent_directories(tmp_path):
    with record(tmp_path / "runs" / "today" / "run.journal"):
        pass
    assert (tmp_path / "runs" / "today" / "run.journal").exists()


def test_replay_installs_the_guard_and_record_does_not(tmp_path):
    path = tmp_path / "run.journal"
    with record(path):
        assert socket.getaddrinfo is _REAL[0]
    with replay(path):
        with pytest.raises(EgressBlocked, match="example.com"):
            socket.getaddrinfo("example.com", 80)
    assert socket.getaddrinfo is _REAL[0]


def test_allowed_hosts_contacted_are_in_the_report(tmp_path):
    path = tmp_path / "run.journal"
    with record(path):
        pass
    with replay(path, allow_hosts=["localhost"]) as rec:
        socket.getaddrinfo("localhost", 5432)
    assert rec.report().allowed_egress == ["localhost:5432"]
    rec.report().write(tmp_path / "report.json")
    assert json.loads((tmp_path / "report.json").read_text())["allowed_egress"] == ["localhost:5432"]


def test_replay_exposes_faithful_timing(tmp_path):
    path = tmp_path / "run.journal"
    with record(path):
        pass
    with replay(path, faithful_timing=True) as rec:
        assert rec.faithful_timing


async def ask(client, question):
    await client.messages.create(model="m", max_tokens=1, messages=[{"role": "user", "content": question}])


def claude(network):
    return anthropic.AsyncAnthropic(api_key="k", max_retries=0, http_client=httpx2.AsyncClient(transport=network))


@pytest.mark.asyncio
async def test_a_divergence_escapes_replay_as_itself_not_the_sdks_wrapper(tmp_path):
    message = {"id": "m", "type": "message", "role": "assistant", "content": [], "model": "m",
               "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1}}
    network = httpx2.MockTransport(lambda r: httpx2.Response(200, json=message))
    path = tmp_path / "run.journal"
    with record(path):
        await ask(claude(network), "refund?")
    with pytest.raises(ReplayMiss, match="request_changed") as err:
        with replay(path):
            await ask(claude(network), "refund now?")  # anthropic wraps every exception in APIConnectionError
    assert isinstance(err.value.__cause__, anthropic.APIConnectionError)


def test_blocked_egress_escapes_replay_as_itself(tmp_path):
    path = tmp_path / "run.journal"
    with record(path):
        pass
    with pytest.raises(EgressBlocked):
        with replay(path):
            try:
                socket.getaddrinfo("example.com", 80)
            except EgressBlocked as exc:
                raise RuntimeError("an SDK's connection error") from exc


def test_overlapping_sessions_are_refused_and_the_first_keeps_working(tmp_path):
    with record(tmp_path / "a.journal") as first:
        with pytest.raises(SessionActive, match="a.journal"):
            with record(tmp_path / "b.journal"):
                pass
        assert active() is first and time.time is not _REAL[1]
    assert not (tmp_path / "b.journal").exists()
    assert (socket.getaddrinfo, time.time, random.Random.seed) == _REAL


def test_a_failed_install_leaves_nothing_patched(tmp_path, monkeypatch):
    def boom(recorder):
        raise RuntimeError("install failed")

    monkeypatch.setattr(agentreplay, "install_entropy", boom)
    with pytest.raises(RuntimeError, match="install failed"):
        with record(tmp_path / "run.journal"):
            pass
    assert (socket.getaddrinfo, time.time) == _REAL[:2] and active() is None
    monkeypatch.undo()
    with record(tmp_path / "again.journal"):  # the session slot was released
        pass


def test_a_closed_recorder_is_no_longer_active(tmp_path):
    rec = Recorder.record_to(tmp_path / "run.journal")
    with use(rec):
        rec.close()
        assert active() is None  # a task outliving its session passes through instead of crashing


@pytest.mark.asyncio
async def test_events_carry_the_spawning_tasks_name(tmp_path):
    path = tmp_path / "run.journal"

    async def child():
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(Network())) as c:
            await c.post(URL, json={})
        time.time()

    async def main():
        async with asyncio.TaskGroup() as group:
            group.create_task(child(), name="child")

    with record(path):
        await asyncio.create_task(main(), name="main")
    with Journal.open(path) as journal:
        calls = [e for e in journal.events() if e.task_id == "child"]
    assert {e.kind for e in calls} >= {"LLM", "TIME"}
    assert {e.parent_task_id for e in calls} == {"main"}


@pytest.mark.asyncio
async def test_user_packages_count_as_user_code_for_call_identity(tmp_path, monkeypatch):
    package = tmp_path / "site-packages" / "myagent"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "import httpx2\n"
        "async def run(transport):\n"
        "    async with httpx2.AsyncClient(transport=transport) as c:\n"
        f"        await c.post({URL!r}, json={{}})\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path / "site-packages"))
    monkeypatch.delitem(sys.modules, "myagent", raising=False)
    import myagent

    for name, packages in (("plain", ()), ("listed", ("myagent",))):
        path = tmp_path / f"{name}.journal"
        with record(path, user_packages=packages):
            await myagent.run(httpx2.MockTransport(Network()))
        with Journal.open(path) as journal:
            [event] = [e for e in journal.events() if e.kind == "LLM"]
        expected = "myagent:run" if packages else f"{__name__}:test_user_packages"
        assert event.call_id.startswith(expected), (name, event.call_id)


def test_user_packages_given_as_one_string_is_refused(tmp_path):
    with pytest.raises(TypeError, match="list of package names"):
        with record(tmp_path / "run.journal", user_packages="myagent"):
            pass


@pytest.mark.asyncio
async def test_a_context_passed_to_create_task_is_the_one_the_task_runs_in(tmp_path):
    import contextvars

    var = contextvars.ContextVar("var", default=None)

    async def sets():
        var.set("set by the task")

    with record(tmp_path / "run.journal"):
        context = contextvars.copy_context()
        await asyncio.create_task(sets(), context=context)
    assert context.get(var) == "set by the task"
