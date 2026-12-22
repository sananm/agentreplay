# agentreplay

**Your agent tests stop costing money and stop being flaky.** Record a real run of your Python LLM agent once. Replay it in CI forever: no tokens, no network, the same result every time, and a loud failure the moment the agent does something the recording doesn't have.

```python
@pytest.mark.replay("runs/refund-8812.journal")
async def test_refund_agent():
    result = await run_agent("refund order 8812")
    assert result.refund_id == "r_99"
```

```bash
pytest --record          # run the agent for real once and write runs/refund-8812.journal
pytest                   # replay it: offline, instant, deterministic
```

agentreplay records every point where nondeterminism enters an agent and serves it back on replay:
- **LLM calls**, captured at the httpx transport under the OpenAI and Anthropic SDKs, including retries, error responses and streams.
- **Local tool calls**: LangChain/LangGraph tools are captured automatically, other functions with `@agentreplay.tool`.
- **The clock**: `time.time()`, `datetime.now()` and friends; sleeps return at once.
- **Randomness**: the global `random` RNG, `uuid4`, `secrets` and `os.urandom`.

The full demo is in [`examples/refund_agent`](examples/refund_agent). It's a LangGraph agent that looks up an order, hits a transient 503, lets the SDK retry, and issues a refund. Its committed journal replays in about 0.05 seconds.

## Install

Not on PyPI yet. Install from GitHub:

```bash
pip install "agentreplay[langchain] @ git+https://github.com/sananm/agentreplay"
```

Drop `[langchain]` if you don't use LangChain tools. The pytest plugin registers itself; no `conftest.py` needed.

## Why not vcrpy?

HTTP cassette libraries like vcrpy also make LLM tests free and offline. The difference shows up when the agent changes. [`tests/test_vs_cassette.py`](tests/test_vs_cassette.py) runs the same refund agent through each change under both tools:

| Change | vcrpy 9.4 | agentreplay |
|---|---|---|
| The prompt changes (`refund order 8813`) | Silently serves the old run: refunds order 8812, no error | `ReplayMiss: request_changed`, with a field-level diff |
| The prompt carries a timestamp, so match on body | `CannotOverwriteExistingCassetteException` on every later run | Replays: the clock is recorded too |
| A tool has a side effect (issuing a refund) | The tool runs again on every replay | Served from the journal, never re-run |
| Matching by default | Method and URL only | Call site first, then the full request |

## Usage

### Outside pytest

```python
import agentreplay

with agentreplay.record("runs/triage.journal"):
    run_agent()

with agentreplay.replay("runs/triage.journal") as rec:
    run_agent()
print(rec.report())  # divergences, and recorded calls the replay never made
```

`replay()` takes:
- `allow_hosts=["localhost:5432"]`: hosts allowed to be contacted live. Their traffic isn't recorded or replayed.
- `faithful_timing=True`: replay streamed chunks with their recorded gaps.
- `user_packages=["myagent"]`: installed packages whose code is your agent's.

The pytest mark takes the same options.

### What a divergence looks like

When the agent makes a call the recording doesn't have, replay stops at that call:

```
agentreplay.divergence.ReplayMiss: request_changed at examples/refund_agent/agent.py:53:
body.messages[0].content: differs at char 18: 'You handle refunds. Refund…' → 'You handle refunds politely. Refund…'
```

Any connection the journal doesn't serve raises `EgressBlocked` instead of reaching the network.

### Other clients and functions

```python
@agentreplay.tool                     # journal a function's result; on replay it isn't called
def charge_card(order_id: str) -> dict: ...

client = rec.wrap(MyLLMClient())      # journal a client's awaited methods
```

Results must survive the journal unchanged. They can be JSON values or pydantic models; LangChain tool results can also be dataclasses, enums and LangGraph types. A result that can't be stored faithfully is refused while recording, not discovered on a later replay. Journals are meant to be committed: replay never imports a module or runs code a journal names. Request headers are kept from an allowlist and credentials in URLs are redacted.

## Supported versions

CI runs the lowest and highest version of every dependency.

| Dependency | Lowest supported |
|---|---|
| Python | 3.11 |
| httpx | 0.28.1 |
| httpx2 | 2.16.2 |
| openai | 3.58.0 |
| anthropic | 2.13.0 |
| langchain-core | 1.8.4 |
| langgraph | 1.2.24 |
| langgraph-checkpoint | 4.3.2 |
| pytest | 9.2.0 |
| pytest-asyncio | 1.5.0 |

Tested on macOS and Linux. Windows and free-threaded Python builds are untested.

## Known limits

**Concurrency**
- Replay refuses journals in which calls overlapped (`ConcurrentJournalRefused`), except parallel tool calls. A scheduler for concurrent runs is planned.
- A sync `graph.invoke()` that runs several tool calls at once can diverge: LangChain draws run ids in worker threads, in a different order each run. `ainvoke()` replays reliably.
- One `record()`/`replay()` session per process.
- Work started with a raw `loop.run_in_executor` (without copying the context) is neither recorded nor replayed. LangChain's own executors copy it.

**What is captured**
- HTTP is captured for httpx and httpx2 clients only. While recording, other clients (`requests`, `aiohttp`) go live unrecorded; on replay the socket guard blocks them with `EgressBlocked`. The guard doesn't cover uvloop, UDP, or sockets created before replay starts.
- Calls to hosts other than OpenAI, Anthropic and Gemini are recorded and replayed, but labelled `TOOL`, not `LLM`.
- RNGs outside `random`/`os` can't be captured or detected: NumPy, `uuid_utils`, other C extensions.
- `random.Random()` instances created before recording are reported as holes when you replay.
- LangChain tool classes defined after `record()` starts aren't wrapped. Output a tool sends through `get_stream_writer()` isn't replayed.
- `rec.wrap()` doesn't cover `async with` on the client or streamed results, and doesn't keep pydantic private attributes.
- Cancelled calls aren't journaled.
- `allow_hosts` traffic isn't replayed: it's live on every run.

**The clock**
- While a session runs, `type(x) is datetime.datetime` is False; `isinstance` works.
- A polling loop that waits on the clock spins on replay, because sleeps return at once.

**Journals**
- A call is identified by its module, function and line offset. Moving it to another function, renaming the module, or adding `tests/__init__.py` (which renames test modules) is a divergence.
- Identities can differ across Python minor versions for calls inside comprehensions or split across lines.
- Secrets inside request and response bodies aren't redacted.

**pytest**
- One journal per test. A parametrized test or a module-level mark needs a path per case.
- anyio tests with a wider-scoped async fixture run in a task the plugin can't reach. Nothing is recorded, and the plugin warns.
- Only the test call is recorded, not its fixtures.

## License

[MIT](LICENSE)
