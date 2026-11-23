# Agent Replay M1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Record a framework-hosted Python LLM agent run to an immutable journal and replay it deterministically in-process, with every uncaptured nondeterminism source detected and reported rather than silently tolerated.

**Architecture:** One `httpx` transport patch captures model calls across every framework; a `contextvars` ambient recorder tells patched code which journal is live; local tool calls are captured by a LangGraph callback adapter; replay serves recorded responses, virtualizes the clock, and installs a socket guard that makes any unwrapped egress a loud error.

**Tech Stack:** Python 3.11+, asyncio, `httpx`, SQLite (stdlib `sqlite3`), `pytest`, `pytest-asyncio`, `langgraph` + `langchain-core` (adapter and demo only).

**Spec:** `docs/superpowers/specs/2026-11-23-agent-replay-design.md`

## Global Constraints

- Python 3.11+. asyncio only — threads and multiprocessing are out of scope for M1.
- Package name `agentreplay` is **provisional** (spec §9). If renamed before Task 1, rename throughout; after Task 1 it is fixed for M1.
- The journal carries `journal_version` from the first commit. Unknown versions are refused, never best-effort parsed.
- `arrival_index`, `completion_index`, `task_id`, `parent_task_id` are populated from M1 even though only M3 consumes them (spec §6.2).
- **Replay never writes to the journal** (spec §6.6). Divergences and taint go to a separate replay report.
- **No silent partial determinism** (spec §3a). Any nondeterminism source not captured must be recorded as a known hole and surfaced on replay.
- M1 replays single-task journals only. A journal containing concurrent tasks is refused with a message naming M3.
- Boundary kinds: `LLM`, `TOOL`, `TIME`, `RAND` (spec §6.1). `RAND` covers `random`, `uuid4()`, `os.urandom`.

## Review Focus

- **More calls on replay than recorded** (agent gained a step): must raise a named divergence identifying the call site, never `IndexError` or `StopIteration`. — Task 5
- **Fewer calls on replay than recorded** (agent lost a step): unconsumed journal events at the end must be reported, not silently passed. — Task 5
- **A journal containing concurrent tasks** replayed under M1's single-task clock: must refuse loudly rather than mis-order sleeps. — Task 7
- **A journal written by the explicit-wrapping path** (retries opaque, spec §6.4) replayed under the transport path: the provenance flag must be honoured so the matcher does not claim retry fidelity it lacks. — Task 10
- **A journal with an unknown `journal_version`**: must refuse with a clear message rather than misparse a future schema. — Task 1

---

### Task 1: Project scaffold, event model, blob store, journal

**Files:**
- Create: `pyproject.toml`, `src/agentreplay/__init__.py`
- Create: `src/agentreplay/events.py`, `src/agentreplay/blobs.py`, `src/agentreplay/journal.py`
- Test: `tests/test_journal.py`, `tests/test_blobs.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `Event` (frozen dataclass with the spec §6.2 field set), `Kind = Literal["LLM","TOOL","TIME","RAND"]`, `Outcome = Literal["ok","exception"]`, `ErrorInfo(type: str, message: str, status: int | None, headers: dict[str,str])`, `Chunk(delta_us: int, blob: str)`; `BlobStore(root: Path)` with `put(data: bytes) -> str` and `get(ref: str) -> bytes`; `Journal.create(path: Path) -> Journal`, `Journal.open(path: Path) -> Journal`, `Journal.append(event: Event) -> None`, `Journal.events() -> list[Event]`, `Journal.version: int`, `JOURNAL_VERSION: int = 1`; `UnsupportedJournalVersion(Exception)`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_blobs.py
def test_put_is_content_addressed_and_deduplicates(tmp_path):
    store = BlobStore(tmp_path)
    a, b = store.put(b"same payload"), store.put(b"same payload")
    assert a == b
    assert store.get(a) == b"same payload"

# tests/test_journal.py
def test_append_and_read_round_trips_all_fields(tmp_path):
    j = Journal.create(tmp_path / "run.journal")
    j.append(event_fixture(kind="LLM", outcome="ok", arrival_index=0, completion_index=0))
    assert j.events()[0] == event_fixture(kind="LLM", outcome="ok", arrival_index=0, completion_index=0)

def test_exception_outcome_round_trips_error_info(tmp_path):
    j = Journal.create(tmp_path / "run.journal")
    err = ErrorInfo(type="APIStatusError", message="rate limited", status=429, headers={"retry-after": "2"})
    j.append(event_fixture(outcome="exception", error=err, response_blob=None))
    assert j.events()[0].error == err

def test_new_journal_stamps_current_version(tmp_path):
    assert Journal.create(tmp_path / "run.journal").version == JOURNAL_VERSION

def test_unknown_version_is_refused(tmp_path):   # Review Focus
    path = write_journal_with_version(tmp_path, JOURNAL_VERSION + 1)
    with pytest.raises(UnsupportedJournalVersion, match=str(JOURNAL_VERSION + 1)):
        Journal.open(path)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_journal.py tests/test_blobs.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'agentreplay'`

- [ ] **Step 3: Implement the scaffold and the three modules**

`pyproject.toml` with a `src/` layout, `requires-python = ">=3.11"`, runtime deps `httpx`, dev deps `pytest`, `pytest-asyncio`. `events.py` holds the dataclasses. `blobs.py` stores each payload at `root/<sha256>` and returns the hex digest as the ref. `journal.py` uses `sqlite3` with one `events` table plus a one-row `meta` table carrying `journal_version`; `open()` reads `meta` first and raises `UnsupportedJournalVersion` before touching `events`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_journal.py tests/test_blobs.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml src/agentreplay tests
git commit -m "feat: event model, content-addressed blob store, versioned journal"
```

---

### Task 2: Ambient recorder context

**Files:**
- Create: `src/agentreplay/context.py`
- Test: `tests/test_context.py`

**Interfaces:**
- Consumes: Task 1 `Journal`.
- Produces: `Recorder` (holds a `Journal`, a `BlobStore`, and `mode: Literal["record","replay"]`); `active() -> Recorder | None`; `use(recorder: Recorder)` as a context manager setting a `contextvars.ContextVar`.

- [ ] **Step 1: Write the failing tests**

```python
def test_active_is_none_outside_any_context():
    assert active() is None

def test_use_sets_and_restores_the_active_recorder(tmp_path):
    rec = Recorder.record_to(tmp_path / "r.journal")
    with use(rec):
        assert active() is rec
    assert active() is None

@pytest.mark.asyncio
async def test_concurrent_tasks_see_their_own_recorder(tmp_path):
    a, b = Recorder.record_to(tmp_path / "a"), Recorder.record_to(tmp_path / "b")
    async def observe(rec):
        with use(rec):
            await asyncio.sleep(0)
            return active()
    assert await asyncio.gather(observe(a), observe(b)) == [a, b]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_context.py -v`
Expected: FAIL — `cannot import name 'Recorder'`

- [ ] **Step 3: Implement `Recorder`, `active()`, and `use()` in `src/agentreplay/context.py`**

A module-level `ContextVar[Recorder | None]`; `use()` sets it and resets the token on exit. Constructors: `Recorder.record_to(path)` and `Recorder.replay_from(path)`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_context.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agentreplay/context.py tests/test_context.py
git commit -m "feat: contextvars ambient recorder"
```

---

### Task 3: Call identity and request hashing

**Files:**
- Create: `src/agentreplay/identity.py`
- Test: `tests/test_identity.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `call_id(depth: int = 2) -> str` — structural identity from the caller's file, line and a per-`(task, site)` occurrence counter; `request_hash(method: str, url: str, body: bytes) -> str`; `reset_counters() -> None`.

- [ ] **Step 1: Write the failing tests**

```python
def test_same_site_in_a_loop_yields_distinct_ids():
    reset_counters()
    ids = [call_id() for _ in range(3)]
    assert len(set(ids)) == 3

def test_same_site_is_stable_across_runs():
    reset_counters(); first = [call_id() for _ in range(3)]
    reset_counters(); second = [call_id() for _ in range(3)]
    assert first == second

def test_different_sites_yield_different_ids():
    reset_counters()
    assert call_id() != _id_from_another_line()

def test_request_hash_ignores_header_order_but_not_body():
    assert request_hash("POST", "u", b'{"a":1}') != request_hash("POST", "u", b'{"a":2}')
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_identity.py -v`
Expected: FAIL — `No module named 'agentreplay.identity'`

- [ ] **Step 3: Implement `call_id`, `request_hash`, `reset_counters` in `src/agentreplay/identity.py`**

Use `sys._getframe(depth)` for file and line; keep occurrence counts in a `ContextVar`-held dict keyed by `(file, line)` so concurrent tasks count independently. `request_hash` is SHA-256 over `method | url | body`; headers are excluded entirely.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_identity.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agentreplay/identity.py tests/test_identity.py
git commit -m "feat: structural call identity and request hashing"
```

---

### Task 4: httpx transport interception — record

**Files:**
- Create: `src/agentreplay/transport.py`
- Test: `tests/test_transport_record.py`

**Interfaces:**
- Consumes: Tasks 1–3.
- Produces: `RecordingTransport(inner: httpx.AsyncBaseTransport, recorder: Recorder)` implementing `handle_async_request`; `install() -> None` and `uninstall() -> None` patching `httpx.AsyncClient._transport_for_url`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.asyncio
async def test_records_one_event_per_request_with_arrival_and_completion(tmp_path):
    rec = Recorder.record_to(tmp_path / "r.journal")
    async with httpx.AsyncClient(transport=RecordingTransport(MockTransport(ok_json), rec)) as c:
        await c.post("https://api.openai.com/v1/chat/completions", json={"m": 1})
    e = rec.journal.events()[0]
    assert (e.kind, e.outcome, e.arrival_index, e.completion_index) == ("LLM", "ok", 0, 0)

@pytest.mark.asyncio
async def test_non_llm_host_is_recorded_as_tool(tmp_path):
    ...
    assert rec.journal.events()[0].kind == "TOOL"

@pytest.mark.asyncio
async def test_http_error_is_recorded_as_exception_outcome_with_status(tmp_path):
    ...  # transport returns 429 with retry-after
    e = rec.journal.events()[0]
    assert (e.outcome, e.error.status, e.error.headers["retry-after"]) == ("exception", 429, "2")

@pytest.mark.asyncio
async def test_each_sdk_retry_attempt_is_its_own_event(tmp_path):
    ...  # inner transport fails twice then succeeds; client has max_retries=2
    assert len(rec.journal.events()) == 3
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_transport_record.py -v`
Expected: FAIL — `cannot import name 'RecordingTransport'`

- [ ] **Step 3: Implement `RecordingTransport`, `install`, `uninstall` in `src/agentreplay/transport.py`**

Classify `kind` by host: `api.openai.com`, `api.anthropic.com`, `generativelanguage.googleapis.com` → `LLM`, everything else → `TOOL`. Assign `arrival_index` when `handle_async_request` is entered and `completion_index` when it returns, from two counters on the `Recorder`. Record `task_id`/`parent_task_id` from `asyncio.current_task()`. A non-2xx response is an `ok` outcome at the transport level only if the SDK treats it so — here, record status and headers always and set `outcome="exception"` for 4xx/5xx so retry attempts are individually visible.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_transport_record.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agentreplay/transport.py tests/test_transport_record.py
git commit -m "feat: httpx transport recording with per-attempt events"
```

---

### Task 5: httpx transport interception — strict replay and divergence

**Files:**
- Modify: `src/agentreplay/transport.py`
- Create: `src/agentreplay/divergence.py`
- Test: `tests/test_transport_replay.py`

**Interfaces:**
- Consumes: Task 4.
- Produces: `ReplayingTransport(recorder: Recorder)`; `Divergence(kind: Literal["unmatched_request","request_changed"], call_site, recorded, observed, detail)`; `ReplayMiss(Exception)` carrying `.divergence`; `ReplayReport` with `divergences: list[Divergence]`, `unconsumed: list[Event]`, `write(path: Path) -> None`; `Recorder.report() -> ReplayReport`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.asyncio
async def test_replay_serves_recorded_body_without_touching_the_network(tmp_path):
    ...
    assert (await client.post(URL, json={"m": 1})).json() == recorded_json

@pytest.mark.asyncio
async def test_recorded_error_is_reproduced_at_the_same_point(tmp_path):
    ...
    assert (await client.post(URL, json={"m": 1})).status_code == 429

@pytest.mark.asyncio
async def test_extra_call_raises_named_divergence_not_indexerror(tmp_path):  # Review Focus
    ...  # journal has 1 event; agent makes 2 calls
    with pytest.raises(ReplayMiss) as exc:
        await client.post(URL, json={"m": 2})
    assert exc.value.divergence.kind == "unmatched_request"
    assert "test_transport_replay.py" in exc.value.divergence.call_site

@pytest.mark.asyncio
async def test_unconsumed_events_are_reported_not_ignored(tmp_path):  # Review Focus
    ...  # journal has 2 events; agent makes 1 call
    assert len(recorder.report().unconsumed) == 1

@pytest.mark.asyncio
async def test_structural_match_with_body_mismatch_reports_a_diff(tmp_path):
    ...
    assert exc.value.divergence.kind == "request_changed"
    assert exc.value.divergence.detail  # non-empty field-level diff
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_transport_replay.py -v`
Expected: FAIL — `cannot import name 'ReplayingTransport'`

- [ ] **Step 3: Implement `ReplayingTransport`, `Divergence`, `ReplayMiss`, `ReplayReport`**

Match on `call_id` first; on a structural hit with a differing `request_hash`, raise `request_changed` with a field-level diff of the JSON bodies. On no structural hit, fall back to a per-`request_hash` FIFO queue; exhausting both raises `unmatched_request`. Events never consumed by the end of the run go in `ReplayReport.unconsumed`. The report writes to a separate file — **never** back into the journal.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_transport_replay.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agentreplay/transport.py src/agentreplay/divergence.py tests/test_transport_replay.py
git commit -m "feat: strict replay transport with divergence reporting"
```

---

### Task 6: Streaming capture and replay

**Files:**
- Create: `src/agentreplay/streaming.py`
- Modify: `src/agentreplay/transport.py`
- Test: `tests/test_streaming.py`

**Interfaces:**
- Consumes: Tasks 4–5.
- Produces: `capture_stream(response: httpx.Response, store: BlobStore) -> list[Chunk]`; `replay_stream(chunks: list[Chunk], *, faithful_timing: bool = False) -> AsyncIterator[bytes]`. `Event.terminated_early` set when the consumer abandons the stream.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.asyncio
async def test_chunks_and_inter_chunk_deltas_are_recorded(tmp_path):
    ...
    assert [c.delta_us > 0 for c in event.chunks[1:]] == [True, True]

@pytest.mark.asyncio
async def test_replay_yields_identical_chunk_sequence(tmp_path):
    assert [c async for c in replay_stream(event.chunks)] == recorded_chunk_bytes

@pytest.mark.asyncio
async def test_abandoning_a_stream_sets_terminated_early(tmp_path):
    ...  # break after the first chunk
    assert event.terminated_early is True

@pytest.mark.asyncio
async def test_default_replay_is_instant(tmp_path):
    start = time.monotonic()
    [c async for c in replay_stream(chunks_with_1s_deltas)]
    assert time.monotonic() - start < 0.1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_streaming.py -v`
Expected: FAIL — `No module named 'agentreplay.streaming'`

- [ ] **Step 3: Implement `capture_stream` and `replay_stream`; wire both into the transports**

One event per call carrying the ordered chunk list (spec §6.2) — not one event per chunk. Each chunk body goes to the blob store; `delta_us` is the gap since the previous chunk. `faithful_timing=True` sleeps the recorded deltas on the virtual clock from Task 7.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_streaming.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agentreplay/streaming.py src/agentreplay/transport.py tests/test_streaming.py
git commit -m "feat: streaming capture and replay with chunk deltas"
```

---

### Task 7: Virtual clock, single-task only

**Files:**
- Create: `src/agentreplay/clock.py`
- Test: `tests/test_clock.py`

**Interfaces:**
- Consumes: Tasks 1–2.
- Produces: `install_clock(recorder: Recorder)`, `uninstall_clock()`; `ConcurrentJournalRefused(Exception)`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.asyncio
async def test_recorded_now_is_served_on_replay(tmp_path):
    assert time.time() == recorded_timestamp

@pytest.mark.asyncio
async def test_sleep_returns_immediately_but_advances_virtual_time(tmp_path):
    before = time.time(); start = time.monotonic()
    await asyncio.sleep(5)
    assert time.time() - before == pytest.approx(5, abs=0.01)
    assert time.monotonic() - start < 0.1

@pytest.mark.asyncio
async def test_concurrent_journal_is_refused_with_a_message_naming_m3(tmp_path):  # Review Focus
    journal = journal_with_two_task_ids(tmp_path)
    with pytest.raises(ConcurrentJournalRefused, match="M3"):
        install_clock(Recorder.replay_from(journal))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_clock.py -v`
Expected: FAIL — `No module named 'agentreplay.clock'`

- [ ] **Step 3: Implement the value-oracle clock in `src/agentreplay/clock.py`**

Patch `time.time`, `time.monotonic`, `datetime.datetime.now` and `asyncio.sleep`. In record mode append `TIME` events; in replay serve them in order and advance a counter. `install_clock` scans the journal for more than one distinct `task_id` and raises `ConcurrentJournalRefused` before patching anything — spec §6.5 requires the refusal to be loud, never a silent mis-ordering.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_clock.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agentreplay/clock.py tests/test_clock.py
git commit -m "feat: single-task virtual clock refusing concurrent journals"
```

---

### Task 8: Entropy capture and hole detection

**Files:**
- Create: `src/agentreplay/entropy.py`
- Test: `tests/test_entropy.py`

**Interfaces:**
- Consumes: Tasks 1–2.
- Produces: `install_entropy(recorder: Recorder)`, `uninstall_entropy()`; `Hole(source: str, call_site: str)`; `Recorder.holes: list[Hole]`; `IncompleteRecording(UserWarning)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_uuid4_is_recorded_and_replayed_identically(tmp_path):
    assert replayed_uuid == recorded_uuid

def test_random_and_urandom_are_recorded(tmp_path):
    assert [e.kind for e in rec.journal.events()] == ["RAND", "RAND"]

def test_unregistered_entropy_source_is_flagged_as_a_hole(tmp_path):
    ...  # a source install_entropy does not patch
    assert rec.holes[0].source == "secrets.token_hex"

def test_replaying_a_journal_with_holes_warns_naming_the_source(tmp_path):
    with pytest.warns(IncompleteRecording, match="secrets.token_hex"):
        ...
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_entropy.py -v`
Expected: FAIL — `No module named 'agentreplay.entropy'`

- [ ] **Step 3: Implement `install_entropy` in `src/agentreplay/entropy.py`**

Patch `random.Random.random`, `uuid.uuid4` and `os.urandom`, recording `RAND` events. Detect the remaining sources by patching `secrets` and `time.time_ns` to append a `Hole` rather than an event. Replay emits an `IncompleteRecording` warning naming every hole — spec §3a forbids a replay that quietly diverges.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_entropy.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agentreplay/entropy.py tests/test_entropy.py
git commit -m "feat: entropy capture and incomplete-recording detection"
```

---

### Task 9: Replay socket guard

**Files:**
- Create: `src/agentreplay/guard.py`
- Test: `tests/test_guard.py`

**Interfaces:**
- Consumes: Task 2.
- Produces: `install_guard()`, `uninstall_guard()`; `EgressBlocked(Exception)` carrying the attempted host and the call site.

- [ ] **Step 1: Write the failing tests**

```python
def test_unwrapped_outbound_connection_raises_naming_host_and_call_site():
    install_guard()
    with pytest.raises(EgressBlocked, match="smtp.example.com"):
        socket.create_connection(("smtp.example.com", 25))

def test_guard_does_not_block_replayed_transport_traffic(tmp_path):
    ...  # full replay run under the guard completes

def test_uninstall_restores_normal_sockets():
    install_guard(); uninstall_guard()
    assert socket.socket.connect is _original_connect
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_guard.py -v`
Expected: FAIL — `No module named 'agentreplay.guard'`

- [ ] **Step 3: Implement the guard in `src/agentreplay/guard.py`**

Patch `socket.socket.connect` and `socket.create_connection` to raise `EgressBlocked` unless a `ContextVar` flag set by `ReplayingTransport` marks the call as journal-served. Include the attempted host and `call_id()`-style call site in the message, so a forgotten boundary reads as a named error rather than a hang.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_guard.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agentreplay/guard.py tests/test_guard.py
git commit -m "feat: replay socket guard blocking unwrapped egress"
```

---

### Task 10: Public API and explicit-wrapping escape hatch

**Files:**
- Modify: `src/agentreplay/__init__.py`
- Create: `src/agentreplay/wrap.py`
- Test: `tests/test_public_api.py`, `tests/test_wrap.py`

**Interfaces:**
- Consumes: Tasks 2, 4–9.
- Produces: `record(path) -> ContextManager[Recorder]`, `replay(path) -> ContextManager[Recorder]` installing transport, clock, entropy and (replay only) guard; `Recorder.wrap(client: T) -> T`; `agentreplay.tool(fn)` decorator resolving the recorder at call time; `Event.provenance: Literal["transport","wrap","callback"]` (`"callback"` is set by Task 11); `RetryFidelityUnavailable(UserWarning)`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.asyncio
async def test_record_then_replay_round_trips_a_whole_run(tmp_path):
    assert replayed_result == recorded_result

@pytest.mark.asyncio
async def test_replay_installs_the_guard_and_record_does_not(tmp_path):
    ...

def test_tool_decorator_applies_at_import_time_before_any_recorder():
    @agentreplay.tool              # module scope, no recorder exists yet
    async def lookup(x): return x
    assert callable(lookup)

@pytest.mark.asyncio
async def test_wrapped_events_are_marked_wrap_provenance(tmp_path):
    assert rec.journal.events()[0].provenance == "wrap"

@pytest.mark.asyncio
async def test_wrap_journal_replayed_under_transport_warns_retries_opaque(tmp_path):  # Review Focus
    with pytest.warns(RetryFidelityUnavailable):
        ...
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_public_api.py tests/test_wrap.py -v`
Expected: FAIL — `cannot import name 'record'`

- [ ] **Step 3: Implement `record`, `replay`, `Recorder.wrap`, `Recorder.tool`**

Both context managers set the ambient recorder (Task 2) then install the subsystems in order: transport, clock, entropy, guard. `wrap` returns a proxy whose awaited methods append events with `provenance="wrap"`; `tool` resolves the recorder through `active()` at call time, so it decorates at import. Replaying a `wrap`-provenance journal under the transport path warns `RetryFidelityUnavailable` — spec §6.4 forbids claiming retry fidelity the recording lacks.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_public_api.py tests/test_wrap.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agentreplay/__init__.py src/agentreplay/wrap.py tests
git commit -m "feat: public record/replay API and explicit wrapping escape hatch"
```

---

### Task 11: LangGraph tool adapter

**Files:**
- Create: `src/agentreplay/adapters/__init__.py`, `src/agentreplay/adapters/langgraph.py`
- Test: `tests/test_langgraph_adapter.py`

**Interfaces:**
- Consumes: Tasks 1–2, 10.
- Produces: `AgentReplayCallback()` — a `langchain_core.callbacks.AsyncCallbackHandler` recording `TOOL` events with `provenance="callback"` on `on_tool_start`/`on_tool_end`/`on_tool_error`; `instrument() -> list[AsyncCallbackHandler]` for passing into a graph's config.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.asyncio
async def test_local_tool_call_is_recorded_as_a_tool_event(tmp_path):
    ...  # graph with one local @tool, invoked under record()
    assert [e.kind for e in rec.journal.events() if e.provenance == "callback"] == ["TOOL"]

@pytest.mark.asyncio
async def test_tool_arguments_and_result_round_trip(tmp_path):
    assert json.loads(store.get(e.request_blob)) == {"order_id": "8812"}

@pytest.mark.asyncio
async def test_tool_error_is_recorded_as_exception_outcome(tmp_path):
    assert e.outcome == "exception"

@pytest.mark.asyncio
async def test_replay_serves_the_tool_result_without_executing_the_function(tmp_path):
    assert side_effect_counter == 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_langgraph_adapter.py -v`
Expected: FAIL — `No module named 'agentreplay.adapters'`

- [ ] **Step 3: Implement `AgentReplayCallback` and `instrument`**

`on_tool_start` opens an event with the serialized arguments and `call_id()`; `on_tool_end`/`on_tool_error` close it. On replay the callback short-circuits execution by returning the recorded result, so the underlying function never runs.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_langgraph_adapter.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agentreplay/adapters tests/test_langgraph_adapter.py
git commit -m "feat: LangGraph tool capture adapter"
```

---

### Task 12: pytest plugin

**Files:**
- Create: `src/agentreplay/pytest_plugin.py`
- Modify: `pyproject.toml` (register the `pytest11` entry point)
- Test: `tests/test_pytest_plugin.py`

**Interfaces:**
- Consumes: Task 10.
- Produces: `@pytest.mark.replay("path/to.journal")`; the `--record` command-line flag.

- [ ] **Step 1: Write the failing tests**

Use pytest's own `pytester` fixture to run generated test files in-process.

```python
def test_marked_test_replays_without_network(pytester):
    pytester.runpytest().assert_outcomes(passed=1)

def test_record_flag_writes_the_journal(pytester, tmp_path):
    pytester.runpytest("--record")
    assert (tmp_path / "r.journal").exists()

def test_divergence_fails_the_test_with_the_call_site_in_the_message(pytester):
    result = pytester.runpytest()
    result.stdout.fnmatch_lines(["*ReplayMiss*unmatched_request*"])

def test_unmarked_tests_are_untouched(pytester):
    pytester.runpytest().assert_outcomes(passed=1)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_pytest_plugin.py -v`
Expected: FAIL — `No module named 'agentreplay.pytest_plugin'`

- [ ] **Step 3: Implement the plugin**

`pytest_addoption` registers `--record`. A hook wrapper around `pytest_runtest_call` enters `record(path)` when `--record` is given and `replay(path)` otherwise, for marked tests only. Register under `[project.entry-points.pytest11]` so it loads without a `conftest.py`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_pytest_plugin.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agentreplay/pytest_plugin.py pyproject.toml tests/test_pytest_plugin.py
git commit -m "feat: pytest plugin with --record and replay mark"
```

---

### Task 13: Demo agent and end-to-end proof

**Files:**
- Create: `examples/refund_agent/agent.py`, `examples/refund_agent/test_refund_agent.py`, `examples/refund_agent/runs/refund-8812.journal`
- Create: `README.md`
- Test: `tests/test_end_to_end.py`

**Interfaces:**
- Consumes: Tasks 10–12.
- Produces: nothing downstream.

- [ ] **Step 1: Write the failing end-to-end test**

```python
def test_recorded_refund_run_replays_with_zero_egress_and_identical_result(pytester):
    result = pytester.runpytest("examples/refund_agent/test_refund_agent.py")
    result.assert_outcomes(passed=1)

def test_changing_the_prompt_produces_a_divergence_naming_the_step(pytester):
    result.stdout.fnmatch_lines(["*request_changed*agent.py*"])

def test_replay_completes_in_under_a_second(pytester):
    assert elapsed < 1.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_end_to_end.py -v`
Expected: FAIL — `examples/refund_agent/agent.py` does not exist

- [ ] **Step 3: Build the demo and record its journal**

A LangGraph agent matching spec §6.2's worked example: look up order 8812, decide a refund, hit a transient 503, retry, succeed. Record once against mock endpoints and commit the journal. `README.md` leads with the pytest example from spec §6.7 and the one-line pitch — tests stop costing money and stop being flaky — not the architecture.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_end_to_end.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add examples README.md tests/test_end_to_end.py
git commit -m "feat: refund agent demo, README, end-to-end replay proof"
```
