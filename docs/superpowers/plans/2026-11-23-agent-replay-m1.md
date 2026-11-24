# Agent Replay M1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Record a framework-hosted Python LLM agent run to an immutable journal and replay it deterministically in-process, with every uncaptured nondeterminism source detected and reported rather than silently tolerated.

**Architecture:** One transport patch on `httpx` and `httpx2` captures model calls across every framework; a `contextvars` ambient recorder tells patched code which journal is live; local tool calls are captured by patching LangChain's `BaseTool` execution seam; replay serves recorded responses, virtualizes the clock, and installs a socket guard that makes any unwrapped egress a loud error.

**Tech Stack:** Python 3.11+, asyncio, `httpx` and `httpx2`, SQLite (stdlib `sqlite3`), `pytest`, `pytest-asyncio`, `langgraph` + `langchain-core` (adapter and demo only).

**Spec:** `docs/superpowers/specs/2026-11-23-agent-replay-design.md`

## Global Constraints

- Python 3.11+. asyncio only — threads and multiprocessing are out of scope for M1.
- Package name `agentreplay` is **provisional** (spec §9). If renamed before Task 1, rename throughout; after Task 1 it is fixed for M1.
- The journal carries `journal_version` from the first commit. Unknown versions are refused, never best-effort parsed.
- `arrival_index`, `completion_index`, `task_id`, `parent_task_id` are populated from M1 even though only M3 consumes them (spec §6.2).
- **Replay never writes to the journal** (spec §6.6). Divergences and taint go to a separate replay report.
- **No silent partial determinism** (spec §3a). Any nondeterminism source not captured must be recorded as a known hole and surfaced on replay.
- **Patch both HTTP stacks.** As of 2026-11, `openai` (3.58) and `anthropic` (2.13) depend on `httpx2`, whose `AsyncClient`/`Client` are distinct classes from `httpx`'s; LangChain/LangGraph sync `.invoke()` goes through `httpx2.Client`. Patching `httpx` alone captures zero model calls. Every transport task covers `httpx.{Client,AsyncClient}` and `httpx2.{Client,AsyncClient}`.
- M1 replays **non-overlapping** journals only. "Concurrent" means boundary events whose lifetimes overlap — *not* "more than one `task_id`": LangGraph runs every node in a fresh `asyncio` task, so a purely sequential graph already has several task ids. An overlapping journal is refused with a message naming M3.
- `arrival_index` and `completion_index` are drawn from **one shared counter** on the `Recorder` (a start and an end each take the next value). Order within each index is preserved, the full interleaving is recoverable for M3, and overlap is decidable: sorted by `arrival_index`, a journal is non-overlapping iff every event arrives after **all** earlier events completed (compare against the running max `completion_index`, not just the previous event's).
- Module-attribute patches miss names bound at import (`from time import time`, `from uuid import uuid4`, `from random import random` — the last is how `openai` computes retry jitter). Each subsystem below either patches at a layer early binding cannot escape, or rebinds matching module globals freezegun-style. A plain `setattr` on the module is never the whole fix.
- **Whatever runs beneath a boundary belongs to that boundary.** TIME/RAND values are served back in recorded order, so record and replay must make the *same* sequence of clock and entropy calls. Code beneath a boundary runs during record but is skipped during replay: the real HTTP stack under the transport (verified: `httpcore2` calls `time.monotonic()` on every request, at `http11.py:225`/`:256`) and a tool's body under the adapter. Its calls would shift every later value onto the wrong caller. So while a boundary's inner work runs, clock and entropy calls pass through to the real functions unrecorded (Tasks 2, 4, 7, 8, 11).
- **User-grade standard (spec §1, §3a). This is a portfolio project built as if strangers will install it:
  - **Supported versions are a tested contract.** Every patched library has a declared lower bound, and CI runs the whole suite at the lowest and the latest resolution (Task 1).
  - **Every patch point verifies itself at install** and raises `UnsupportedLibraryVersion` naming the package and version if it is missing. An SDK upgrade must fail loudly, never record an empty journal (Tasks 4 and 11).
  - **Secrets never reach disk** (spec §6.2, Task 4).
  - **The public API is typed** (`py.typed`), and known limits are documented in the README (Task 13).
- Boundary kinds: `LLM`, `TOOL`, `TIME`, `RAND` (spec §6.1). `RAND` covers `random`, `uuid4()`, `os.urandom`.

## Review Focus

- **More calls on replay than recorded** (agent gained a step): must raise a named divergence identifying the call site, never `IndexError` or `StopIteration`. — Task 5
- **Fewer calls on replay than recorded** (agent lost a step): unconsumed journal events at the end must be reported, not silently passed. — Task 5
- **A journal containing overlapping events** replayed under M1's single-task clock: must refuse loudly rather than mis-order sleeps — while a sequential multi-task LangGraph journal must be *accepted*. — Task 7
- **Model calls through the real SDK client** (`httpx2`-based): must be captured, not just calls through a hand-built `httpx` client. — Task 4
- **Unwrapped egress through asyncio/anyio**: must surface as `EgressBlocked` itself, not buried in an anyio `ExceptionGroup`, and must not leak a DNS query. — Task 9
- **A journal written by the explicit-wrapping path** (retries opaque, spec §6.4) replayed under the transport path: the provenance flag must be honoured so the matcher does not claim retry fidelity it lacks. — Task 10
- **Credentials in a recording**: the API key used while recording must not appear in any byte of the journal or blob store, whether it travelled in a header or a query parameter (Gemini's `?key=`). — Task 4
- **A patched library upgraded past a supported version**: must raise `UnsupportedLibraryVersion`, never silently record nothing. — Tasks 4, 11
- **A journal with an unknown `journal_version`**: must refuse with a clear message rather than misparse a future schema. — Task 1

---

### Task 1: Project scaffold, event model, blob store, journal

**Files:**
- Create: `pyproject.toml`, `src/agentreplay/__init__.py`, `src/agentreplay/py.typed`, `.github/workflows/ci.yml`
- Create: `src/agentreplay/events.py`, `src/agentreplay/blobs.py`, `src/agentreplay/journal.py`
- Test: `tests/test_journal.py`, `tests/test_blobs.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `Event` (frozen dataclass with the spec §6.2 field set **plus `provenance: Literal["transport","wrap","adapter"]`**. It is in the v1 schema from the first commit, because adding it in Task 10 would change a format already stamped `journal_version = 1`), `Kind = Literal["LLM","TOOL","TIME","RAND"]`, `Outcome = Literal["ok","exception"]`, `ErrorInfo(type: str, message: str, status: int | None, headers: dict[str,str])`, `Chunk(delta_us: int, blob: str)`; `BlobStore(root: Path)` with `put(data: bytes) -> str` and `get(ref: str) -> bytes`; `Journal.create(path: Path) -> Journal`, `Journal.open(path: Path) -> Journal`, `Journal.append(event: Event) -> None`, `Journal.events() -> list[Event]`, `Journal.version: int`, `JOURNAL_VERSION: int = 1`; `UnsupportedJournalVersion(Exception)`.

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
    j.append(event_fixture(kind="LLM", outcome="ok", arrival_index=0, completion_index=1, provenance="wrap"))
    assert j.events()[0] == event_fixture(kind="LLM", outcome="ok", arrival_index=0, completion_index=1, provenance="wrap")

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

`pyproject.toml` with a `src/` layout and `requires-python = ">=3.11"`. It has **no required runtime deps**: `httpx`, `httpx2` and `langchain_core` are each patched only if importable, and an optional extra `[langchain]` pins the supported `langchain-core` and `langgraph-checkpoint` ranges (the latter supplies the tool-result serializer, Task 11). The dev group holds `pytest`, `pytest-asyncio`, `httpx`, `httpx2`, `openai`, `anthropic`, `langchain-core`, `langgraph` and `vcrpy`, each with an explicit lower bound; those bounds *are* the supported-version contract. `ci.yml` runs the suite on Python 3.11 and 3.14 × `uv sync --resolution lowest-direct` and `uv sync --resolution highest`, so both ends of every range are exercised from the first commit. `events.py` holds the dataclasses. `blobs.py` stores each payload at `root/<sha256>` and returns the hex digest as the ref. `journal.py` uses `sqlite3` with one `events` table plus a one-row `meta` table carrying `journal_version`; `open()` reads `meta` first and raises `UnsupportedJournalVersion` before touching `events`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_journal.py tests/test_blobs.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml src/agentreplay tests .github
git commit -m "feat: event model, content-addressed blob store, versioned journal"
```

---

### Task 2: Ambient recorder context

**Files:**
- Create: `src/agentreplay/context.py`
- Test: `tests/test_context.py`

**Interfaces:**
- Consumes: Task 1 `Journal`.
- Produces: `Recorder` (holds a `Journal`, a `BlobStore`, and `mode: Literal["record","replay"]`); `active() -> Recorder | None`; `use(recorder: Recorder)` as a context manager setting a `contextvars.ContextVar`; `beneath()` as a context manager marking "inside a boundary's inner work" and `is_beneath() -> bool` (a second `ContextVar[bool]`), consumed by Tasks 4, 7, 8 and 11.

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

@pytest.mark.asyncio
async def test_beneath_is_scoped_and_inherited_by_child_tasks():
    assert not is_beneath()
    with beneath():
        assert await asyncio.create_task(_read_is_beneath())   # anyio happy-eyeballs spawns tasks
    assert not is_beneath()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_context.py -v`
Expected: FAIL — `cannot import name 'Recorder'`

- [ ] **Step 3: Implement `Recorder`, `active()`, and `use()` in `src/agentreplay/context.py`**

A module-level `ContextVar[Recorder | None]`; `use()` sets it and resets the token on exit. Constructors: `Recorder.record_to(path)` and `Recorder.replay_from(path)`. `beneath()` is the same set/reset pattern on its own `ContextVar[bool]`; child tasks inherit it because tasks copy the context at creation.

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
- Produces: `call_id(counts: dict) -> str` — structural identity from the **first user frame** on the stack plus an occurrence counter held in `counts` (the caller passes `Recorder.site_counts`, so concurrent tests never share counters); `call_site() -> str` (the same frame as `file:line`, for error messages); `request_hash(method: str, url: str, body: bytes) -> str`.

**Why not a fixed stack depth.** The call is made from inside the transport, so `sys._getframe(2)` lands in HTTP-client internals — verified: it is `httpx2/_client.py:1875` for *every* model call, which collapses identity to a bare counter. Walk outward to the first frame whose file is not under `site-packages`, the stdlib, or `agentreplay` itself. Under LangGraph this is the user's node function (verified: the awaiting coroutine frames stay on the stack inside each node task).

**Why counters are per run, not per task (deviation from spec §6.4).** LangGraph gives every node step a fresh task, so a per-task counter restarts at 0 each time the ReAct loop re-enters the same node, and two different model calls receive the same `call_id`. Task scoping only becomes meaningful once task identity is itself deterministic, which is M3 scheduler work. In M1, journals are non-overlapping, so one per-run counter is unambiguous.

- [ ] **Step 1: Write the failing tests**

```python
def test_same_site_in_a_loop_yields_distinct_ids():
    counts = {}
    ids = [call_id(counts) for _ in range(3)]
    assert len(set(ids)) == 3

def test_same_site_is_stable_across_runs():
    assert _three_ids_from_one_site({}) == _three_ids_from_one_site({})

def test_different_sites_yield_different_ids():
    counts = {}
    assert call_id(counts) != _id_from_another_line(counts)

def test_identity_skips_library_frames():
    # helper lives in a module installed under site-packages-like path via monkeypatched sys.path
    assert "test_identity.py" in call_site_through_fake_library()

@pytest.mark.asyncio
async def test_same_site_in_fresh_tasks_yields_distinct_ids():
    counts = {}
    ids = [await asyncio.create_task(_async_id(counts)) for _ in range(2)]  # LangGraph shape
    assert ids[0] != ids[1]

def test_request_hash_depends_on_body():
    assert request_hash("POST", "u", b'{"a":1}') != request_hash("POST", "u", b'{"a":2}')
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_identity.py -v`
Expected: FAIL — `No module named 'agentreplay.identity'`

- [ ] **Step 3: Implement `call_id`, `call_site`, `request_hash` in `src/agentreplay/identity.py`**

Walk `sys._getframe().f_back` until a frame's `co_filename` is outside `site-packages`, `sysconfig.get_paths()["stdlib"]`, and the `agentreplay` package directory. If none is found (fully prebuilt agent), use the outermost library frame, so identity degrades to the occurrence counter rather than failing. Key `counts` by `(file, line)`. `request_hash` is SHA-256 over `method | url | body`; headers are excluded entirely.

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
- Produces: `RecordingTransport(inner, recorder: Recorder)` implementing both `handle_async_request` and `handle_request`; `install() -> None` and `uninstall() -> None` patching `_transport_for_url` on **all four** client classes: `httpx.AsyncClient`, `httpx.Client`, `httpx2.AsyncClient`, `httpx2.Client` (each package imported only if installed). Verified: both `httpx` 0.28 and `httpx2` 2.16 route every request through `_transport_for_url`, and SDK clients subclass `httpx2.AsyncClient`, so a class-level patch reaches them.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.asyncio
async def test_records_one_event_per_request_with_arrival_and_completion(tmp_path):
    rec = Recorder.record_to(tmp_path / "r.journal")
    async with httpx.AsyncClient(transport=RecordingTransport(MockTransport(ok_json), rec)) as c:
        await c.post("https://api.openai.com/v1/chat/completions", json={"m": 1})
    e = rec.journal.events()[0]
    assert (e.kind, e.outcome, e.arrival_index, e.completion_index) == ("LLM", "ok", 0, 1)  # shared counter

@pytest.mark.asyncio
async def test_real_openai_sdk_client_is_captured(tmp_path):  # Review Focus
    install()
    sdk = openai.AsyncOpenAI(api_key="x", http_client=httpx2.AsyncClient(transport=MockTransport(ok_chat)))
    with use(rec := Recorder.record_to(tmp_path / "r.journal")):
        await sdk.chat.completions.create(model="m", messages=[])
    assert [e.kind for e in rec.journal.events()] == ["LLM"]

@pytest.mark.parametrize("client_cls", ALL_FOUR_CLIENT_CLASSES)
def test_every_client_class_is_patched(client_cls, tmp_path):
    ...  # sync and async, httpx and httpx2: one event each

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
async def test_credentials_never_reach_disk(tmp_path):  # Review Focus
    ...  # requests carrying Authorization, x-api-key, api-key headers and a ?key= query param, all "sk-SECRET-123"
    assert not any(b"sk-SECRET-123" in f.read_bytes() for f in tmp_path.rglob("*") if f.is_file())

def test_missing_patch_point_raises_unsupported_library_version(monkeypatch):  # Review Focus
    monkeypatch.delattr(httpx2.AsyncClient, "_transport_for_url")
    with pytest.raises(UnsupportedLibraryVersion, match="httpx2"):
        install()

@pytest.mark.asyncio
async def test_each_sdk_retry_attempt_is_its_own_event(tmp_path):
    ...  # inner transport fails twice then succeeds; client has max_retries=2
    assert len(rec.journal.events()) == 3
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_transport_record.py -v`
Expected: FAIL — `cannot import name 'RecordingTransport'`

- [ ] **Step 3: Implement `RecordingTransport`, `install`, `uninstall` in `src/agentreplay/transport.py`**

Classify `kind` by host: `api.openai.com`, `api.anthropic.com`, `generativelanguage.googleapis.com` → `LLM`, everything else → `TOOL`. Assign `arrival_index` when the handler is entered and `completion_index` when it returns, both from the **one shared counter** on the `Recorder` (Global Constraints). The call to the inner transport (including reading a streamed body) runs inside `beneath()`. Wrapping happens only when `active()` is a recorder; otherwise return the inner transport unchanged. That also makes calls from other threads (e.g. LangSmith's background tracer, which never inherits the context) pass through unrecorded. Record `task_id`/`parent_task_id` from `asyncio.current_task()`. A non-2xx response is an `ok` outcome at the transport level only if the SDK treats it so — here, record status and headers always and set `outcome="exception"` for 4xx/5xx so retry attempts are individually visible.

**Redaction** happens before hashing and storage, so the hash never depends on a secret either. The request blob holds the method, the URL with credential-like query params (`key`, `api_key`, `apikey`, `token`, `access_token`, `sig`) replaced by `REDACTED`, allowlisted headers only (`content-type`, `accept`, `openai-beta`, `anthropic-version`, `anthropic-beta`), and the body. Response headers drop `set-cookie`.

**Self-check:** `install()` raises `UnsupportedLibraryVersion(package, version)` if an importable client class lacks `_transport_for_url`, before patching anything.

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
- Produces: `capture_stream(response: httpx.Response, store: BlobStore) -> list[Chunk]`; `replay_stream(chunks: list[Chunk]) -> AsyncIterator[bytes]`, instant (the `faithful_timing` flag is added in Task 7, which builds the virtual clock it sleeps on). `Event.terminated_early` set when the consumer abandons the stream.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.asyncio
async def test_chunks_and_inter_chunk_deltas_are_recorded(tmp_path):
    ...  # mock stream awaits asyncio.sleep(0.002) between its 3 chunks; an instant mock can yield delta 0
    assert [c.delta_us >= 1_000 for c in event.chunks[1:]] == [True, True]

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

One event per call carrying the ordered chunk list (spec §6.2) — not one event per chunk. Each chunk body goes to the blob store; `delta_us` is the gap since the previous chunk, measured with the real `time.perf_counter_ns` captured at import, so it is unaffected by Task 7's patches.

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
- Modify: `src/agentreplay/streaming.py` (add `faithful_timing`)
- Test: `tests/test_clock.py`

**Interfaces:**
- Consumes: Tasks 1–2, 6.
- Produces: `install_clock(recorder: Recorder)`, `uninstall_clock()`; `ConcurrentJournalRefused(Exception)`; the `faithful_timing: bool = False` keyword on Task 6's `replay_stream`, which sleeps each recorded `delta_us` through the patched `asyncio.sleep`, so it advances virtual time without real waiting.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.asyncio
async def test_recorded_now_is_served_on_replay(tmp_path):
    assert time.time() == recorded_timestamp

@pytest.mark.asyncio
async def test_sleep_returns_immediately_but_advances_virtual_time(tmp_path):
    before = time.time(); start = REAL_PERF_COUNTER()   # captured before install; never measure with a patched clock
    await asyncio.sleep(5)
    assert time.time() - before == pytest.approx(5, abs=0.01)
    assert REAL_PERF_COUNTER() - start < 0.1

@pytest.mark.asyncio
async def test_event_loop_timers_still_fire_while_monotonic_is_served(tmp_path):
    # verified failure mode: loop.time() calls time.monotonic(); serving a recorded value freezes the loop
    await asyncio.wait_for(SLOW_REAL_IO(0.05), timeout=1)

def test_early_bound_time_is_rebound(tmp_path):
    from time import time as early_time        # simulates a library's import-time binding
    ...  # under replay, early_time() returns the recorded value

@pytest.mark.asyncio
async def test_clock_calls_beneath_a_boundary_are_not_journaled(tmp_path):
    ...  # record: agent calls time.time(); real HTTP request (httpcore2 calls time.monotonic()); agent calls time.time()
    assert [e.kind for e in rec.journal.events()] == ["TIME", "LLM", "TIME"]
    ...  # replay of the same agent serves both TIME values to the agent, in order, with no unconsumed events

@pytest.mark.asyncio
async def test_faithful_timing_advances_virtual_time_without_waiting(tmp_path):
    before = time.time(); start = REAL_PERF_COUNTER()
    [c async for c in replay_stream(chunks_with_1s_deltas, faithful_timing=True)]
    assert time.time() - before == pytest.approx(2, abs=0.01)
    assert REAL_PERF_COUNTER() - start < 0.1

def test_sync_time_sleep_is_virtualized(tmp_path):
    ...  # SDK sync retry backoff uses time.sleep

def test_sequential_multi_task_journal_is_accepted(tmp_path):  # Review Focus
    install_clock(Recorder.replay_from(journal_of_sequential_langgraph_nodes(tmp_path)))  # 2 task ids, no overlap

def test_overlapping_journal_is_refused_with_a_message_naming_m3(tmp_path):  # Review Focus
    journal = journal_with_overlapping_events(tmp_path)   # arrival 0, arrival 1, completion 2, completion 3
    with pytest.raises(ConcurrentJournalRefused, match="M3"):
        install_clock(Recorder.replay_from(journal))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_clock.py -v`
Expected: FAIL — `No module named 'agentreplay.clock'`

- [ ] **Step 3: Implement the value-oracle clock in `src/agentreplay/clock.py`**

Patch `time.time`, `time.monotonic`, `time.sleep`, `datetime.datetime.now` and `asyncio.sleep`. (`anyio.sleep`, used by the SDKs' async retry backoff, routes through `asyncio.sleep` — verified. Their sync backoff calls `time.sleep`.) In record mode append `TIME` events; in replay serve them in order and advance a counter. Every patched function first checks `is_beneath()` and, if set, calls the real function without recording or serving (Global Constraints).

Two traps, both verified:
- **The event loop reads `time.monotonic` too.** `BaseEventLoop.time()` calls it, and with a served value the loop never wakes. Before patching, pin `asyncio.base_events.BaseEventLoop.time` to the captured real `time.monotonic`, and restore it on uninstall.
- **Early bindings escape a module `setattr`.** After patching, walk `sys.modules` and rebind any module global that `is` one of the original functions (the freezegun technique). Skip `asyncio`, `anyio`, `httpcore*`, `httpx*` and `agentreplay`; their timing is the runtime's, not the agent's.

`install_clock` refuses a journal if, sorted by `arrival_index`, any event arrives before the running max `completion_index` of the events before it. Also test the nested case: A arrives, B arrives and completes, C arrives, A completes. That journal must be refused. It raises `ConcurrentJournalRefused` before patching anything. Do **not** count distinct `task_id`s: a sequential LangGraph graph has one task per node (verified), and that rule would refuse every LangGraph journal, the M1 demo included.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_clock.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agentreplay/clock.py src/agentreplay/streaming.py tests/test_clock.py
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
def test_early_bound_uuid4_is_replayed_identically(tmp_path):
    from uuid import uuid4                      # import-time binding, as libraries do
    assert replayed_uuid == recorded_uuid

def test_module_level_random_and_randint_replay_identically(tmp_path):
    from random import random, randint          # openai's retry jitter uses `from random import random`
    assert replayed_draws == recorded_draws

def test_secrets_replays_identically(tmp_path):
    assert replayed_token == recorded_token     # secrets -> SystemRandom -> random._urandom

def test_unseeded_private_random_instance_is_flagged_as_a_hole(tmp_path):
    random.Random().random()
    assert rec.holes[0].source == "random.Random(seed=None)"

def test_entropy_beneath_a_boundary_is_not_journaled(tmp_path):
    ...  # a multipart upload through the real transport draws os.urandom inside httpx2
    assert [e.kind for e in rec.journal.events()] == ["RAND", "TOOL"]   # only the install-time seed + the request

def test_replaying_a_journal_with_holes_warns_naming_the_source(tmp_path):
    with pytest.warns(IncompleteRecording, match="time.time_ns"):
        ...
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_entropy.py -v`
Expected: FAIL — `No module named 'agentreplay.entropy'`

- [ ] **Step 3: Implement `install_entropy` in `src/agentreplay/entropy.py`**

Do **not** patch `random.Random.random` or `uuid.uuid4`. Verified: module-level `random.random()` is a method bound to a hidden instance at import, so a class patch misses it, and it misses `randint`/`choice` too, and `from uuid import uuid4` escapes a module patch. Capture at the layers early binding cannot escape:
- **Global RNG:** on install, draw a seed (record) or read it (replay), emit one `RAND` event, and call `random.seed(seed)`. This covers `random()`, `randint`, `choice` and every early-bound alias. Verified.
- **OS entropy:** patch `os.urandom` and `random._urandom` to record or serve bytes as `RAND` events. This covers `uuid4` (it looks up `os.urandom` at call time), `secrets` and `SystemRandom`. Verified for early-bound `uuid4` and `secrets.token_hex`.
- **Beneath a boundary:** the `os.urandom`/`random._urandom` patches and the hole detectors check `is_beneath()` first and pass through. This matters in practice: `httpx2` draws `os.urandom(16)` for multipart boundaries during record only. The global-RNG seed needs no such check: it is drawn once at install.
- **Holes:** patch `random.Random.seed` so a `None` seed (an unseeded private instance, seeded from C-level entropy) appends a `Hole`. Patch `time.time_ns` and `time.perf_counter_ns` the same way.

Replay emits an `IncompleteRecording` warning naming every hole, because spec §3a forbids a replay that quietly diverges. Document the residual, undetectable gap: C extensions with their own RNG (e.g. NumPy's `default_rng()`).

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
- Consumes: Tasks 2–3 (`call_site()` for the error message).
- Produces: `install_guard(allow_hosts: Iterable[str] = ())`, `uninstall_guard()`, `allowed_egress() -> list[str]` (allowed hosts actually contacted, for the replay report); `EgressBlocked(Exception)` carrying the attempted host and the call site.

- [ ] **Step 1: Write the failing tests**

```python
def test_unwrapped_outbound_connection_raises_naming_host_and_call_site():
    install_guard()
    with pytest.raises(EgressBlocked, match="smtp.example.com"):
        socket.create_connection(("smtp.example.com", 25))

@pytest.mark.asyncio
async def test_async_client_egress_surfaces_as_egressblocked_without_dns(tmp_path):  # Review Focus
    install_guard()
    with pytest.raises(EgressBlocked, match="example.com"):   # not an anyio ExceptionGroup
        await httpx2.AsyncClient().get("http://example.com")
    assert dns_lookups == []

def test_guard_does_not_block_replayed_transport_traffic(tmp_path):
    ...  # full replay run under the guard completes

def test_allow_hosts_admits_local_infrastructure_and_reports_it():
    install_guard(allow_hosts=["127.0.0.1:5432"])
    socket.getaddrinfo("127.0.0.1", 5432)                 # allowed
    with pytest.raises(EgressBlocked):
        socket.getaddrinfo("127.0.0.1", 6379)             # same host, other port
    assert allowed_egress() == ["127.0.0.1:5432"]

def test_uninstall_restores_normal_sockets():
    install_guard(); uninstall_guard()
    assert socket.socket.connect is _original_connect
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_guard.py -v`
Expected: FAIL — `No module named 'agentreplay.guard'`

- [ ] **Step 3: Implement the guard in `src/agentreplay/guard.py`**

Patch `socket.getaddrinfo` first, and `socket.socket.connect` for literal-IP addresses, to raise `EgressBlocked`. Verified: blocking only at `connect` leaks the DNS query, and under async `httpx2` the error arrives wrapped in an anyio happy-eyeballs `ExceptionGroup` (with a `CancelledError` context). Blocking at `getaddrinfo` raises a clean `EgressBlocked` with no lookup. Normalise the host (it arrives as `bytes`). `AF_UNIX` and `socketpair` stay allowed, since the event loop's self-pipe uses them. No "journal-served" flag is needed: `ReplayingTransport` never opens a socket. Include the host and `call_site()` in the message, so a forgotten boundary reads as a named error rather than a hang. An `allow_hosts` entry is `host` (any port) or `host:port`, checked against the `(host, port)` pair that both `getaddrinfo` and `connect` receive. The message on a blocked call names `allow_hosts` as the remedy.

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
- Produces: `record(path) -> ContextManager[Recorder]`, `replay(path, *, allow_hosts: Iterable[str] = ()) -> ContextManager[Recorder]` (allowed hosts contacted are written to `ReplayReport.allowed_egress`) installing transport, clock, entropy and (replay only) guard; `Recorder.wrap(client: T) -> T`; `agentreplay.tool(fn)` decorator resolving the recorder at call time; `RetryFidelityUnavailable(UserWarning)`. (Sets `Event.provenance`, defined in Task 1, to `"wrap"`.)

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

Both context managers set the ambient recorder (Task 2) then install the subsystems in order: transport, tool adapter (Task 11, when `langchain_core` is importable), clock, entropy, guard (replay only). `wrap` returns a proxy whose awaited methods append events with `provenance="wrap"`; `tool` resolves the recorder through `active()` at call time, so it decorates at import. Replaying a `wrap`-provenance journal under the transport path warns `RetryFidelityUnavailable` — spec §6.4 forbids claiming retry fidelity the recording lacks.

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
- Create: `src/agentreplay/adapters/__init__.py`, `src/agentreplay/adapters/langchain_tools.py`
- Test: `tests/test_langgraph_adapter.py`

**Interfaces:**
- Consumes: Tasks 1–3, 10.
- Produces: `install_tool_adapter()` / `uninstall_tool_adapter()`, called by `record()`/`replay()` when `langchain_core` is importable. They wrap the class-own `_run`/`_arun` of `BaseTool` and every subclass, recording `TOOL` events with `provenance="adapter"`. The user passes nothing into the graph config.

**Why not a callback handler.** Verified: LangChain ignores the return value of `on_tool_start`. A callback can observe a tool but cannot stop it from running, so replay would re-execute every side effect. Patching `BaseTool.arun`/`run` is wrong too: `ToolNode` hands the tool a tool-call dict and expects a `ToolMessage` back, which those methods build after execution (verified: it raises `TypeError: Tool ... returned unexpected type`). The seam is `self._run(...)` / `self._arun(...)`, called *before* output formatting. Verified: patching those short-circuits execution in async and sync compiled graphs, for `@tool` (`StructuredTool`) and custom `BaseTool` subclasses, and `ToolMessage`s still come out correctly.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.asyncio
async def test_local_tool_call_is_recorded_as_a_tool_event(tmp_path):
    ...  # compiled StateGraph with ToolNode([lookup_order]), invoked under record()
    assert [e.kind for e in rec.journal.events() if e.provenance == "adapter"] == ["TOOL"]

@pytest.mark.asyncio
async def test_tool_arguments_and_result_round_trip(tmp_path):
    assert json.loads(store.get(e.request_blob)) == {"order_id": "8812"}  # run_manager/config excluded

@pytest.mark.asyncio
async def test_tool_error_is_recorded_as_exception_outcome(tmp_path):
    assert e.outcome == "exception"

@pytest.mark.asyncio
async def test_replay_serves_the_tool_result_without_executing_the_function(tmp_path):
    assert side_effect_counter == 0
    assert tool_message.content == recorded_result          # ToolNode still gets a ToolMessage

def test_sync_graph_invoke_is_also_short_circuited(tmp_path):
    assert side_effect_counter == 0

def test_custom_basetool_subclass_is_covered(tmp_path):
    ...  # class Custom(BaseTool) with its own _run

def test_tool_body_clock_and_entropy_are_not_journaled(tmp_path):
    ...  # tool body calls time.time() and uuid4(); recorded journal holds only the TOOL event for it

@pytest.mark.parametrize("result", [
    {"a": [1]}, "text", Order(id="8812", total=9.5),          # JSON, str, pydantic
    Command(update={"messages": []}, goto="agent"),          # LangGraph control flow
])
def test_rich_tool_results_round_trip(result, tmp_path):
    assert replayed_result == result and type(replayed_result) is type(result)

def test_content_and_artifact_tuple_is_restored_as_a_tuple(tmp_path):
    ...  # @tool(response_format="content_and_artifact") returning ("txt", {"raw": 1})

def test_unserializable_tool_result_fails_at_record_time_naming_the_tool(tmp_path):
    with pytest.raises(UnserializableToolResult, match="lookup_order"):
        ...  # tool returns an arbitrary object with no serializer

def test_replay_never_imports_a_module_to_decode_a_result(tmp_path):
    ...  # journal names a class from a module not in sys.modules
    with pytest.raises(UntrustedResultType, match="usertypes.Order"): ...
    assert "usertypes" not in sys.modules                  # refused, not imported, not degraded to dict

def test_nested_user_type_is_restored_not_degraded_to_dict(tmp_path):
    ...  # tool returns {"order": Order(...)}; replayed value's "order" is an Order
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_langgraph_adapter.py -v`
Expected: FAIL — `No module named 'agentreplay.adapters'`

- [ ] **Step 3: Implement `install_tool_adapter`**

At install, walk `BaseTool` and its subclasses recursively via `__subclasses__()`. Wrap each `_run`/`_arun` found in that class's own `__dict__`, keeping sync and async distinct with `inspect.iscoroutinefunction`, and mark each wrapper so it is never wrapped twice. The wrapper consults `active()`. With no recorder, it calls through. When recording, it calls through inside `beneath()`, so the tool body's clock and entropy calls are not journaled. It appends a `TOOL` event, serializing the arguments with `run_manager` and `config` dropped and keying identity with `call_id()`. When replaying, it serves the recorded result, or re-raises the recorded error, without calling the original.

**Result encoding.** Use LangGraph's own checkpoint serializer, `JsonPlusSerializer(pickle_fallback=False)` from `langgraph-checkpoint`, which the `[langchain]` extra adds; never `pickle`, because journals are committed and shared. Verified: it round-trips JSON values, `str`, pydantic models, `datetime`, `ToolMessage` and `Command`, and raises `TypeError` on arbitrary objects. Store its `(type_tag, bytes)` pair in the result blob.
- **Record:** turn that `TypeError` into `UnserializableToolResult` naming the tool and the result type, so the failure happens while recording, not on a later replay.
- **Replay, tuples:** tuples come back as lists (verified). When the tool's `response_format == "content_and_artifact"`, convert the two-element list back to a tuple.
- **Record, types:** walk the result through dicts, lists, tuples, and pydantic and dataclass fields, and store every non-builtin `(module, qualname)` it reaches alongside the blob.
- **Replay, user classes:** before decoding, refuse with `UntrustedResultType` if any stored pair's module is not already in `sys.modules`. Then decode with exactly those pairs as `allowed_msgpack_modules`. Two verified behaviours force this. With no allowlist, the serializer *imports* whatever module the journal names. With an allowlist, a type outside it is silently returned as a plain `dict`, a wrong-typed replay that §3a forbids. So the refusal has to happen before decoding, never after. A journal can then only reconstruct classes the user's own code has loaded, and never triggers an import.

**Self-check:** before wrapping, assert that `BaseTool` still defines `_run` and `_arun` and that `inspect.getsource(BaseTool.arun)` still dispatches through `self._arun`. Otherwise raise `UnsupportedLibraryVersion("langchain-core", version)`. A contract test (`test_custom_basetool_subclass_is_covered` and the ToolNode tests) exercises the seam end to end, at both ends of the CI version matrix.

`shortcut: BaseTool subclasses defined after install are not wrapped; upgrade by hooking __pydantic_init_subclass__ if users define tools lazily.`

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_langgraph_adapter.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agentreplay/adapters tests/test_langgraph_adapter.py
git commit -m "feat: LangChain tool capture adapter"
```

---

### Task 12: pytest plugin

**Files:**
- Create: `src/agentreplay/pytest_plugin.py`
- Modify: `pyproject.toml` (register the `pytest11` entry point)
- Test: `tests/test_pytest_plugin.py`

**Interfaces:**
- Consumes: Task 10.
- Produces: `@pytest.mark.replay("path/to.journal", allow_hosts=[...])` (`allow_hosts` optional, passed through to `replay()`); the `--record` command-line flag.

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
- Create: `README.md`, `CHANGELOG.md`, `LICENSE` (MIT unless the author picks otherwise)
- Test: `tests/test_end_to_end.py`, `tests/test_vs_cassette.py`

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

# tests/test_vs_cassette.py: executable form of spec §6.9; same agent, same change, both tools
def test_changed_prompt_passes_silently_under_vcrpy_default_matching():
    assert vcr_replay_of_changed_prompt().answer == recorded_answer      # verified vcrpy 9.4 behaviour

def test_changed_prompt_raises_divergence_under_agentreplay():
    with pytest.raises(ReplayMiss, match="request_changed"): ...

def test_timestamped_prompt_breaks_vcrpy_body_matching_but_not_agentreplay():
    ...  # vcrpy match_on=[..., "body"] -> CannotOverwriteExistingCassetteException; agentreplay replays

def test_tool_side_effect_reruns_under_vcrpy_but_not_agentreplay():
    assert (vcr_side_effects, agentreplay_side_effects) == (1, 0)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_end_to_end.py -v`
Expected: FAIL — `examples/refund_agent/agent.py` does not exist

- [ ] **Step 3: Build the demo and record its journal**

A LangGraph agent matching spec §6.2's worked example: look up order 8812, decide a refund, hit a transient 503, retry, succeed. Record once against mock endpoints and commit the journal. `README.md` leads with the pytest example from spec §6.7 and the one-line pitch — tests stop costing money and stop being flaky — not the architecture. It then gives, in order:
- **"Why not vcrpy?"**: the four `test_vs_cassette.py` results as a table.
- **Supported versions**: generated from the `pyproject.toml` lower bounds.
- **Known limits**: non-overlapping journals only until M3, C-extension RNGs undetectable, tools defined after `record()` not captured, and `allow_hosts` traffic not replayed.

`CHANGELOG.md` starts at `0.1.0`. The journal format version is called out as the compatibility promise.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_end_to_end.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add examples README.md CHANGELOG.md LICENSE tests/test_end_to_end.py tests/test_vs_cassette.py
git commit -m "feat: refund agent demo, README, end-to-end replay proof"
```
