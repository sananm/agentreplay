# Deterministic record/replay for Python LLM agents

**Date:** 2026-11-23
**Status:** Draft for approval
**Author:** design conversation, Sanan Moinuddin

---

## 1. Intent and why

LLM agent runs cannot be reproduced. Re-running an agent that misbehaved gives a
different execution, so debugging is guesswork, regression tests are flaky, and
every test run costs API money. The nondeterminism is not mysterious — it enters
at a small number of identifiable boundaries (model calls, tool calls, the
clock, randomness) — but no existing tool captures all of them in-process in
Python.

This project builds that tool, and a benchmark that measures honestly whether a
replay system actually works.

**Why this person is building it.** One goal:

**An open-source engineering artifact built to the standard of a tool with
real users**, demonstrable to recruiters during a Spring 2027 graduation job
search that is already underway. Adoption is *not* a success criterion;
user-grade quality is. Every decision is made as if strangers will install it:
safe defaults, loud failures, documented limits.

The fidelity benchmark (§6.8) is part of that artifact: it is how the tool
proves its claims, not a separate research track.

**What the prior art survey found** (2026-11-23, detail in §5):

- Five independent record/replay tools built in 2026. **All have zero GitHub
  stars** except `agrepl` (30), which has an arXiv paper attached.
- `agrepl` is proxy-based, models execution as an explicitly sequential step
  list, never mentions concurrency, and its headline fidelity metric is
  circular — it proves stored responses equal stored responses.
- The only Python entry (`agent-vcr`) is a cassette library abandoned after two
  days of commits.
- The two most serious implementations (`TraceForge`, `reaatech/agent-replay`)
  are TypeScript. `TraceForge` is three days old and moving fast.
- Nobody virtualizes the clock. Nobody captures local (non-HTTP) tool calls from
  a proxy. Nobody reproduces completion-order scheduling.

---

## 2. Goals

1. **Record a Python agent run and replay it deterministically in-process**,
   capturing model calls, local tool functions, the clock, and randomness — not
   only HTTP traffic.
2. **Reproduce concurrent boundary-event ordering**, including completion order,
   so an agent whose logic branches on which call finished first replays
   faithfully.
3. **Report divergence precisely** when a replay does not match: where, why, and
   what remains comparable downstream.
4. **Ship a pytest integration** so a recorded run becomes a deterministic,
   zero-cost CI test. This is the adoption hook and the thing that gets
   installed.
5. **Produce a fidelity benchmark** that measures replay systems against the
   agent's own execution trace, and evaluate the five existing tools with it.

---

## 3. Non-goals

- **Not an observability platform.** LangSmith, Langfuse, and Helicone own
  tracing and dashboards. This tool re-executes; it does not visualize.
- **Not a framework.** The user does not rewrite their agent into a workflow
  model. That is Temporal's and anchora's trade, and refusing it is the pitch.
- **Not language-agnostic in v1.** Python only. A network-boundary recorder for
  other languages is a possible later companion, not the core.
- **Not process-level or filesystem snapshotting.** Firecracker and friends
  cover that; it is orthogonal.
- **Not simulation.** Replay reports what happened. Counterfactual branching is
  supported only behind an explicit, marked soundness boundary (§6.6).

## 3a. Anti-goals

Things that would make this a failure even if the code works:

- **Requiring agent code restructuring to adopt.** If adoption costs a rewrite,
  it has lost to doing nothing.
- **Silent partial determinism.** A replay that looks faithful but isn't is
  worse than no tool at all, because it produces confident wrong conclusions.
  Every unsound replay must announce itself.
- **Portfolio-grade shortcuts.** Anything a real user would trip over is a
  defect even if nobody is using it yet: secrets written into a journal that
  gets committed, a silent no-op after an SDK upgrade, undocumented behaviour,
  an untested supported version.

---

## 4. Constraints

- **Solo developer, part-time**, alongside a final semester and a job search.
- **No deadline.** Milestones are ordered by dependency, not by date, and each
  ships when it meets the quality bar in §1. Speed never justifies a cut.
- **Hardware:** MacBook M3 Pro (18 GB), desktop with RTX 5080 (32 GB DDR5). Not
  compute-bound; irrelevant to this design except for running local models in
  tests.
- **Python 3.11+**, asyncio. Threads are explicitly out of scope for v1.
- **The target user runs agents inside a framework** — LangGraph, CrewAI, the
  OpenAI Agents SDK — not hand-rolled SDK loops. This is the single most
  consequential constraint in this document: it is what forces §5.4 and rules
  out the simpler path in §5.3.

---

## 5. Approaches considered

### 5.1 Network proxy (rejected as the core)

Intercept at the transport layer with a MITM proxy; the agent needs no code
changes at all. This is `agrepl`'s design.

**Why not:** structurally blind to everything that is not HTTP. Local Python
tool functions — which is most tools — are invisible. So are `time.time()`,
`random`, and `asyncio` scheduling. `agrepl`'s own Limitations section concedes
it captures network I/O but not filesystem or database state. The guarantee is
too weak to be the product's core claim, and "deterministic" with four silent
holes in it violates the anti-goal above.

Language-agnosticism is a genuine benefit, which is why this survives as an
optional later companion rather than being discarded entirely.

### 5.2 Framework plugin, e.g. LangGraph middleware (rejected as the core)

Hook into one framework's existing callback or checkpointer system. Much less
machinery; the framework already exposes node boundaries.

**Why not:** ties the project's fate to one framework's users and roadmap.
LangGraph also already occupies the adjacent space with time-travel — which
notably is *not* deterministic (its docs state replay re-executes nodes and LLM
calls fire again), so the gap is real, but building inside their abstraction
means competing with a built-in feature on their terms. Good as a v2
integration, wrong as the foundation.

### 5.3 In-process library, explicit wrapping (**escape hatch, not the primary path**)

The user wraps their clients and decorates their tools:

```python
rec = agentreplay.Recorder("runs/refund-8812")
client = rec.wrap(AsyncOpenAI())

@rec.tool
async def lookup_order(order_id: str) -> dict: ...
```

**Why this cannot be the primary path:** the target user (§4) runs agents inside
a framework. In LangGraph, CrewAI or the OpenAI Agents SDK they do not construct
the model client and do not call tool functions directly — there is nothing to
hand to `rec.wrap()` and nothing to decorate. Explicit wrapping serves
hand-rolled SDK loops only, which is not who this is for.

It survives as the **escape hatch**: hand-rolled code, and any boundary the
adapters in §5.4 miss. It is also by far the cleanest surface to test the journal
and matcher against, so it gets built first even though it ships as the secondary
path.

### 5.4 Transport-layer interception (**chosen for v1**)

```python
import agentreplay; agentreplay.record()
```

Patch `httpx` at the transport layer, plus `time`, `random`, and the asyncio task
factory. Every Python LLM framework ultimately issues model calls through
the `httpx` family — as of 2026-11 the OpenAI and Anthropic SDKs depend on
`httpx2`, whose client classes are distinct from `httpx`'s, so both are patched —
and that **one interception layer covers every framework**, with no
per-framework work for model calls at all.

Tool calls are the exception. A local Python tool function executed inside a
framework's runtime never touches the network, so the transport layer cannot see
it. Those are captured by **small per-framework adapters** hooked into each
framework's existing tool-invocation callbacks — `on_tool_start`/`on_tool_end`
in LangChain and LangGraph, and the equivalents elsewhere. One adapter ships in
v1; the rest are additive and individually small. **LangGraph is the recommended
first adapter**: largest user base, and its own non-deterministic time-travel
gives the benchmark (§6.8) a direct comparison.

**Trade-off:** fragile across library versions, and patched stack traces are
miserable to debug. Precedent exists (`vcrpy`, `freezegun`, `pytest-recording`),
so this is a known-hard rather than unknown-hard problem.

**A bonus that falls out.** Intercepting at `httpx` puts the boundary *below* the
SDK's own retry machinery, so per-attempt timeouts, backoff sleeps and transient
429s each become their own event. Wrapping at the method level would have buried
an N-attempt sequence inside one event and forced a `max_retries=0` caveat.
Benchmark cases C2 and C5 are therefore reachable in v1 instead of deferred.

**Decision:** 5.4 ships; 5.3 is built first as the test surface and retained as
the escape hatch. This reverses the obvious ordering — the safer, simpler path
would have been to ship explicit wrapping and add interception later — and the
reversal is driven entirely by the target user being on a framework. The simpler
path does not reach them, and a tool nobody can adopt fails §3a.

> **Note:** this proxy-vs-in-process call follows from the prior-art survey
> above rather than from a stated requirement. It is the one decision in this
> document most worth overturning on review.

---

## 6. Design

### 6.1 The boundary abstraction

Every nondeterministic input crosses a *boundary*. Four kinds:

| Kind   | Covers                                            |
|--------|---------------------------------------------------|
| `LLM`  | Model calls, including streaming chunk boundaries  |
| `TOOL` | Local function and remote tool invocations         |
| `TIME` | `now()`, `sleep()`, timeouts, backoff              |
| `RAND` | RNG draws, sampling seeds, `uuid4()`, `os.urandom` |

Everything between boundaries is ordinary deterministic Python and is simply
re-executed.

### 6.1a Reaching boundaries without plumbing

Patched code has to know *which* journal is active, and the pytest surface in
§6.7 calls a bare `run_agent(...)` with no recorder in sight. Both resolve
through an **ambient recorder**: the patched transport, the patched clock, and
the §5.3 wrappers alike bind not to a specific recorder but to a *lookup*. At
call time each consults whichever recorder is active in a
`contextvars.ContextVar`, so identical machinery serves recording, replay and
no-op pass-through depending on what the context holds.

Consequences:

- `@rec.tool` is applicable at import time, before any recorder exists.
- Lifecycle is one active recorder per context, so concurrent tests — and
  concurrent tasks inside one test — each resolve correctly.
- The pytest mark sets the context for the test's duration. The user's agent
  code is untouched, satisfying the no-restructuring anti-goal.

Recording under pytest uses a `--record` flag that runs the same test live
against the real APIs and writes the journal, vcrpy-style. One test function is
both the recorder and the replayer.

### 6.1b Replay isolation and unwrapped nondeterminism

Code between boundaries is re-executed, and that code can do anything its author
wrote — write files, hit a database, send email. In CI that is unacceptable: a
"zero-cost deterministic test" that mails a real customer is a safety failure,
not merely a determinism one.

Replay therefore installs a **socket guard** that raises on any outbound
connection not served from the journal. Real agents legitimately talk to local
infrastructure, such as a Postgres or Redis checkpointer, so the guard takes an explicit
`allow_hosts` list (`host` or `host:port`). The default is empty, and every allowed
host actually contacted is listed in the replay report, so an exception is
never silent. Unwrapped network access becomes a loud
error naming the call site rather than a silent escape. (`agrepl` takes the same
posture at the proxy layer, refusing all outbound TCP in strict mode; this is the
in-process equivalent.)

The guard doubles as the network half of hole detection. The remaining holes —
`time`, `random`, `uuid4`, `os.urandom` — are cheap to catch by patching those
entry points and flagging unregistered use into the journal. **Both ship in M1**,
not M2: §3a forbids silent partial determinism, and a replay that quietly
diverges because the agent called `uuid4()` is precisely that. Detection is
cheap, so there is no reason to defer it.

M1's determinism claim is therefore bounded but honest: *model calls and
registered tools replay exactly; every other source of nondeterminism is detected
and reported, never silently tolerated.*

### 6.2 The journal

Append-only, so a crashed run is still replayable up to the crash. One event per
boundary crossing:

```
seq                 monotonic write order
arrival_index       order the call was made in
completion_index    order the call resolved in
call_id             structural identity (§6.4)
kind                LLM | TOOL | TIME | RAND
outcome             ok | exception
request_hash        for validation
request_blob        content-addressed ref
response_blob       content-addressed ref (null on exception)
error               type, message, status, provider headers (null on ok)
chunks              ordered [(delta_us, size)], null if not streamed; the body is stored once, in response_blob
terminated_early    stream abandoned before completion
started_at          virtual clock
ended_at            virtual clock
task_id             asyncio task
parent_task_id      spawning task
journal_version     format version, per file
```

**Exceptions are first-class.** A transient 429 or a timeout is an outcome to be
reproduced, not an error in the recorder; benchmark case C5 is unreachable
without the `error` field round-tripping type, message, status and provider
headers.

**Streaming is one event per call**, carrying an ordered chunk array with
inter-chunk deltas — not one event per chunk. Matching stays at call granularity,
which is the only level at which a request hash means anything. Replay serves
chunks instantly by default, with recorded deltas behind a flag. Streaming
record/replay is M1 (most real agents stream, so the M1 demo needs it); faithful
early-cancellation, case C3, is M3.

**Concurrency fields are populated from M1** even though only M3 consumes them,
so journals recorded under M1 remain replayable under M3. The format carries
a version from the first commit.

**Secrets never reach disk.** Journals are meant to be committed to a repo
and shared, so request headers are persisted from an allowlist only
(`content-type`, `accept`, provider version headers), and URL query parameters named
like credentials (`key`, `api_key`, `token`, …) are replaced with `REDACTED`
before hashing and storage. Response headers drop `set-cookie`. A test asserts
that no recorded byte contains the API key used during recording.

Bodies go in a **content-addressed blob store** — prompts are large and repeat
heavily across steps, so deduplication is a real win. SQLite for the event
index; blobs on disk.

Recording `arrival_index` *and* `completion_index` separately is what makes §6.3
possible, and is the single most important schema decision here.

### 6.3 Concurrency — the differentiating piece

An agent fans out three tool calls. In the recording, B resolved first, then A,
then C, and the agent appended results in completion order and fed that list to
the next prompt. A replay that resolves them in a different order produces a
different prompt, a different request hash, and a divergence on the next step.

`TraceForge` solves the adjacent problem — when *identical* requests race, each
caller must receive the response its position originally got — by keying its
FIFO queues on arrival order. That fixes response-to-caller assignment under
`Promise.all`. It does **not** reproduce completion order, so an agent that
branches on which call finished first still diverges.

The design here: replay installs an **asyncio task factory** and a scheduler
that resolves recorded futures in recorded `completion_index` order. Each awaited
boundary blocks until it is that event's turn. The agent's own control flow then
observes the same interleaving it observed during recording.

The tractability argument, which is why this is a solo project and not a
research group: general deterministic replay (`rr`, VM-level) must order every
shared memory access with a logical clock. Agents share state only at coarse,
nameable points — on the order of tens of boundary events per run. Ordering
those is a vastly smaller problem.

**v1 scope:** asyncio only. Threads and multiprocessing are out.

### 6.4 Call identity and matching

Hybrid, because neither half works alone:

- **Structural identity** — `call_id` = (first user-code call site, occurrence
  count). Per-task scoping is deferred to M3: LangGraph runs each node step in a
  fresh task, so task identity is not stable until the scheduler makes it so. Survives reordering. Requires deterministic control flow between
  boundaries.
- **Request hash** — validates that the structurally-matched event is really the
  same call. Catches the case where code changed underneath.

A structural match with a hash mismatch is a **divergence**, reported with a
diff. It is never a silent fall-through to a live call — that is the anti-goal.

Note that `agrepl` uses only a content hash (`SHA256(method | url | body)`) with
exact match, and lists dynamic request bodies as a known limitation: any agent
whose prompts embed a timestamp defeats it. The structural half is what fixes
that.

**Where the boundary sits relative to SDK retries.** Because interception is at
the `httpx` transport (§5.4), the boundary sits *below* the SDK's retry
machinery: each attempt is its own event with its own sleep, jitter and status,
so an N-attempt sequence appears as N events. That is what makes benchmark cases
C2 and C5 reachable in v1. The explicit-wrapping escape hatch (§5.3) sits above
retries instead, so journals recorded that way carry a flag marking retries
opaque, and the matcher does not pretend otherwise.

### 6.5 Clock and randomness

A virtual clock seeded from the journal. `now()` serves recorded values;
`sleep()` and backoff return immediately but advance virtual time; RNG seeds
from the journal. Without this, a timeout that fired during recording does not
fire during replay, and the bug being chased evaporates.

**Value oracle versus scheduler.** Returning immediately and advancing a counter
suffices only while one task runs. Under concurrency it is wrong: if task A
sleeps 5s and task B sleeps 1s and both return instantly, their relative order is
lost, and reproducing it requires the clock to *drive* the loop — which is the
scheduler in §6.3.

So **M1 ships the value-oracle clock restricted to single-task journals, and
refuses loudly to replay any journal whose boundary events overlap in time.**
(Not "more than one task": LangGraph runs each sequential node in its own task.) (It comes
nearly free: §5.4 patches `time` already.) M3 replaces it with a discrete-event
clock fused into the scheduler. This honours §3a's no-silent-lies rule without
dragging M3's hardest work forward, at the cost of the oracle being partly
throwaway — an acceptable trade at roughly a hundred lines.

Hole detection for these sources ships in M1 (§6.1b), not alongside the clock: a
replay built on an incomplete recording must announce itself from the first
release.

### 6.6 Divergence reporting

Divergence is the **product**, not the failure mode. Changing a prompt and
replaying an old recording is *supposed* to diverge; the question the user has
is where and why.

On a miss, report:

- **Where** — call site, step index, task.
- **Why** — no structural match, versus structural match with a request diff.
- **The diff** — field-level, against the recorded request.
- **What remains comparable** — which downstream events are still sound.

Three policies:

| Policy   | Behavior on divergence                                   |
|----------|----------------------------------------------------------|
| `strict` | Raise immediately. The CI default.                       |
| `hybrid` | Fall through to the live API, mark the journal tainted.  |
| `report` | Continue, collect every divergence, summarize at the end.|

**The comparability rule, conservatively.** Deciding what stays sound after a
divergence is a real dependency analysis, and a plausible-but-wrong rule produces
confidently wrong reports — exactly the §3a failure. v1 therefore uses a rule
that is conservative by construction: nothing after a diverged event *in the same
task* is comparable, and events in other tasks are marked `POSSIBLY_AFFECTED`
rather than sound, because v1 does not track value provenance across tasks.
Tightening this later is an improvement; guessing generously now is a bug.

**Replay never writes to the journal.** The `hybrid` policy's taint marker, and
every divergence record, go to a separate replay report. The journal stays an
immutable shareable artifact — CI runs must not mutate a recording they share.

**Branching soundness.** Editing a recorded response to explore a counterfactual
invalidates everything after it — the model would have continued differently
given different history. Downstream events are marked `UNSOUND` and are either
replayed with a loud warning or forced live. This boundary is explicit and
never silent; being rigorous here is a correctness property and a likely
differentiator, since the survey suggests others are loose about it.

### 6.7 The adoption surface

```python
@pytest.mark.replay("runs/refund-8812.journal")
async def test_refund_agent():
    result = await run_agent("refund order 8812")
    assert result.refund_id == "r_99"
```

Record a real run once; replay it in CI forever. Zero tokens, deterministic,
loud on divergence. The pitch is one sentence — *your agent tests stop costing
money and stop being flaky* — and requires nobody to care about the
architecture.

### 6.8 The benchmark

`agrepl` defines fidelity as `F = 1 − |D(E,E')|/|E|` and then proves the
divergence set is empty because all values are served from the stored trace.
The metric is true by construction; it measures nothing.

An honest metric compares the **agent's own emitted trace** — its decisions,
tool invocations, and control-flow path — between the original run and the
replay, under conditions designed to break naive implementations:

| Case | Stresses                                        |
|------|-------------------------------------------------|
| C1   | Concurrent fan-out with completion-order dependence |
| C2   | Timeout and exponential-backoff paths           |
| C3   | Streaming with early cancellation               |
| C4   | Local tools reading mutable external state      |
| C5   | Retry storms and transient errors               |
| C6   | Prompts embedding timestamps (dynamic bodies)   |

Run the suite against this tool, `agrepl`, `TraceForge`, `agent-vcr`,
`reaatech/agent-replay`, and LangGraph time-travel. The deliverable is a table
of where each one breaks, and the correction to `agrepl`'s metric.

**Where ground truth comes from.** If the reference trace were read out of this
tool's own journal, the metric would inherit the circularity it exists to fix. It
doesn't: C1–C6 are *synthetic agents written by the benchmark*, and each emits its
own decision trace — which branch it took, which tool it chose, what order it
observed — on a side channel no system under test touches. The baseline is that
self-report from the single original run; because the agents are ours, there is
nothing to re-derive. Nothing needs retrofitting into the recorder.

This also makes the suite cross-language: the six agents are written twice, in
Python and TypeScript, so `TraceForge` and `reaatech/agent-replay` can be measured
on identical cases. That doubling is genuine extra work and is the main cost of
covering three of the five competitors.

### 6.9 Positioning against HTTP cassette libraries

`vcrpy`/`pytest-recording` already make LLM tests free and offline, and they
support `httpx2`. The question every reader will ask is *why not those*. The
difference has to be shown, not asserted:

- **A changed prompt is silently served the old response.** vcrpy's default
  matcher ignores the body (verified, vcrpy 9.4: a replay sending a different
  prompt receives the recorded reply with no error). This tool raises a
  divergence with a field-level diff.
- **Matching on body instead breaks on dynamic prompts.** Any timestamp in the
  prompt (benchmark C6) defeats it. Structural identity (§6.4) does not.
- **Local tools, the clock and randomness are invisible to a cassette.** Tool
  side effects re-execute on every replay; here they are served.

The M1 demo carries this as an executable side-by-side test, and the README
leads with it.

---

## 7. Milestones

| # | Contents |
|---|----------|
| M1 | `httpx`/`httpx2` transport interception (§5.4), secret redaction (§6.2), CI version matrix with install-time self-checks (§8), ambient recorder (§6.1a), journal + blob store, sequential record/replay including streaming, single-task clock (§6.5), replay socket guard and hole detection (§6.1b), one LangGraph tool adapter, pytest plugin, explicit-wrapping escape hatch, one real agent demo with the cassette side-by-side (§6.9). Shippable. |
| M2 | Divergence reporting (§6.6), further framework adapters, hardening across SDK versions. Public release; post to HN and r/LocalLLaMA. |
| M3 | Concurrency scheduling (§6.3), discrete-event clock, early-cancellation fidelity, the benchmark (§6.8) with its results table published in the README. |

M1 is the first complete, releasable increment: sequential agents record and
replay end to end, and every uncaptured source is reported. Nothing in it is
cut for time. A milestone is done when its plan's Review Focus cases pass at
both ends of the CI version matrix, not when a date arrives.

---

## 8. Risks

- **Five prior tools, ~zero adoption.** No longer a project risk, because adoption
  is not a success criterion (§1). It is kept as context: it is why §6.9
  must prove the difference from cassette libraries rather than assume it.
- **`TraceForge` is three days old and moving fast.** *Mitigation:* different
  language ecosystem (TS vs Python); watch the repo; if it ships Python
  bindings, reassess.
- **Monkey-patching fragility** across `httpx` and SDK versions — now in M1
  rather than deferred, because the target user is on a framework (§5.4). This
  risk got materially worse when that was settled. It has already happened once: the
  SDKs moved from `httpx` to `httpx2` (§5.4). *Mitigation:* a CI matrix over the
  lowest and latest supported versions of every patched library; contract tests
  that exercise each patch point; and an install-time self-check that raises
  `UnsupportedLibraryVersion` when a patch point is missing, so an upgrade fails
  loudly instead of recording an empty journal. Explicit wrapping (§5.3) remains
  a working fallback whenever a patch breaks.

---

## 9. Left to the builder

- Journal storage: SQLite index + on-disk blobs is the recommendation. The field
  set is fixed in §6.2; physical layout, indexing and blob compression are open.
- Precise interception points for `httpx`, `openai`, and `anthropic` SDK
  versions.
- Whether `TOOL` boundaries capture arguments by value or by content hash for
  large payloads.
- Package and CLI naming.
