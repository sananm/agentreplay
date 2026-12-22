# Changelog

## Compatibility promise

Journals carry a format version (`journal_version`, currently **1**). Every release reads every journal written with the same format version; a release that changes the format bumps it, and an older journal then fails loudly with `UnsupportedJournalVersion` rather than replaying wrongly. Re-record with `pytest --record`.

## 0.1.0 (unreleased)

First release.

- `record()` / `replay()` context managers, and `rec.report()` listing divergences and unconsumed calls.
- HTTP capture at the httpx and httpx2 transports: retries, error responses, and streams with their chunk timing.
- Strict replay: matched by call site, validated by request hash; a changed or extra call raises `ReplayMiss` with a field-level diff.
- Virtual clock and randomness capture: the global RNG is seeded from the journal, OS entropy is recorded read by read.
- Socket guard on replay: any connection the journal doesn't serve raises `EgressBlocked`, except `allow_hosts`.
- `@agentreplay.tool` and `rec.wrap(client)` for functions and clients the transport can't see.
- LangChain/LangGraph tools captured automatically, including interrupts, `Command` results and parallel tool calls.
- pytest plugin: `@pytest.mark.replay(path)` and `pytest --record`.
- Journal format version 1.
