"""LangChain/LangGraph tools: every BaseTool's `_run`/`_arun` is a boundary with provenance "adapter".

The seam is `_run`/`_arun`, below `run`/`arun`: a callback cannot stop a tool from running, and `run`/`arun`
build the ToolMessage that ToolNode expects only after the tool returns, so replay serves the raw result there.

Results are encoded with LangGraph's checkpoint serializer (never pickle), and decoded by a strict hook of our
own: LangGraph's decoder imports any module a payload names and calls any callable on its allowlist, and
degrades a type it cannot rebuild to a plain dict. Ours never imports, rebuilds only value types (pydantic
models, dataclasses, enums, named tuples and LangGraph's own safe types) from already-imported modules, and
raises instead of degrading.

shortcut: BaseTool subclasses defined after install are not wrapped; upgrade by hooking
__pydantic_init_subclass__ if users define tools lazily.
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import importlib.metadata
import inspect
import sys
from typing import Any

import ormsgpack
from langchain_core.tools import BaseTool
from langchain_core.tools.base import _get_runnable_config_param
from langgraph.checkpoint.serde import jsonplus
from langgraph.checkpoint.serde._msgpack import SAFE_MSGPACK_METHODS, SAFE_MSGPACK_TYPES

from agentreplay.transport import UnsupportedLibraryVersion
from agentreplay.wrap import UnserializableResult, UntrustedResultType, _Call, _lookup, _request_body


class UnserializableToolResult(UnserializableResult):
    pass


_originals: dict[tuple[type, str], Any] = {}


def install_tool_adapter() -> None:
    if _originals:
        return
    _check_seam()
    for cls in dict.fromkeys(_with_subclasses(BaseTool)):
        for name in ("_run", "_arun"):
            fn = cls.__dict__.get(name)
            if fn is not None:
                _originals[cls, name] = fn
                setattr(cls, name, _boundary(fn))


def uninstall_tool_adapter() -> None:
    for (cls, name), fn in _originals.items():
        setattr(cls, name, fn)
    _originals.clear()


def _with_subclasses(cls: type) -> Any:
    yield cls
    for sub in cls.__subclasses__():
        yield from _with_subclasses(sub)


def _check_seam() -> None:
    try:
        dispatches = "self._run," in inspect.getsource(BaseTool.run) and "self._arun(" in inspect.getsource(
            BaseTool.arun
        )
    except OSError:  # installed without sources: the contract tests are the only check
        dispatches = True
    if not ("_run" in BaseTool.__dict__ and "_arun" in BaseTool.__dict__ and dispatches):
        raise UnsupportedLibraryVersion(
            f"langchain-core {importlib.metadata.version('langchain-core')}: BaseTool no longer runs tools through "
            "_run/_arun; agentreplay cannot intercept this version"
        )


def _boundary(fn: Any) -> Any:
    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def _arun(self: BaseTool, *args: Any, **kwargs: Any) -> Any:
            call = _ToolCall.start("TOOL", self.name, args, _tool_input(self, kwargs))
            if call is None:  # no session, or inside another boundary (BaseTool._arun running _run in a thread)
                return await fn(self, *args, **kwargs)
            call.tool = self
            if call.replaying:
                return call.serve()
            with call:
                return call.done(await fn(self, *args, **kwargs))

        return _arun

    @functools.wraps(fn)
    def _run(self: BaseTool, *args: Any, **kwargs: Any) -> Any:
        call = _ToolCall.start("TOOL", self.name, args, _tool_input(self, kwargs))
        if call is None:
            return fn(self, *args, **kwargs)
        call.tool = self
        if call.replaying:
            return call.serve()
        with call:
            return call.done(fn(self, *args, **kwargs))

    return _run


def _tool_input(tool: BaseTool, kwargs: dict) -> dict:
    plumbing = _plumbing(type(tool))
    return {k: v for k, v in kwargs.items() if k not in plumbing}


@functools.cache
def _plumbing(cls: type) -> frozenset[str]:
    """The keyword arguments LangChain adds for its own use: the run manager and the RunnableConfig."""
    names = {"run_manager"}
    for method in (cls._run, cls._arun):
        if param := _get_runnable_config_param(method):
            names.add(param)
    return frozenset(names)


class _ToolCall(_Call):
    provenance = "adapter"
    tool: BaseTool

    def encoded(self, result: Any) -> tuple[dict, bytes]:
        what = f"tool {self._name!r} returned a {type(result).__qualname__}"
        try:
            type_, data = jsonplus.JsonPlusSerializer(pickle_fallback=False).dumps_typed(result)
        except TypeError as exc:
            raise UnserializableToolResult(f"{what}, which LangGraph's serializer cannot store: {exc}") from exc
        # the replayed value must be the recorded one, type for type: check now, not on a later replay
        try:
            faithful = _same(self._shaped(decode_result(type_, data, self._name)), result)
        except UntrustedResultType as exc:
            raise UnserializableToolResult(f"{what}, which replay could not rebuild: {exc}") from exc
        if not faithful:
            raise UnserializableToolResult(
                f"{what}, which does not survive the journal unchanged (tuples come back as lists, for example)"
            )
        return {"type": type_}, data

    def decoded(self, meta: dict, body: bytes) -> Any:
        return self._shaped(decode_result(meta["type"], body, self._name))

    def _shaped(self, value: Any) -> Any:
        # run()/arun() unpack a (content, artifact) pair and require a tuple; msgpack returns a list
        if self.tool.response_format == "content_and_artifact" and type(value) is list and len(value) == 2:
            return tuple(value)
        return value


def _same(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return len(a) == len(b) and all(_same(k, k2) and _same(a[k], b[k2]) for k, k2 in zip(a, b))
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return bool(a == b)


def decode_result(type_: str, data: bytes, tool_name: str) -> Any:
    if type_ == "null":
        return None
    if type_ == "bytes":
        return data
    if type_ == "bytearray":
        return bytearray(data)
    if type_ != "msgpack":
        raise UntrustedResultType(f"the recorded result of tool {tool_name!r} has the unsupported encoding {type_!r}")
    refused: list[UntrustedResultType] = []

    def hook(code: int, data: bytes) -> Any:
        try:
            return _rebuilt(code, data, hook)
        except UntrustedResultType as exc:
            refused.append(exc)
            raise

    try:
        return ormsgpack.unpackb(data, ext_hook=hook, option=ormsgpack.OPT_NON_STR_KEYS)
    except ValueError:
        if refused:  # ormsgpack replaces a hook's exception with "ext_hook failed": raise the innermost refusal
            raise refused[0] from None
        raise


def _rebuilt(code: int, data: bytes, hook: Any) -> Any:
    fields = ormsgpack.unpackb(data, ext_hook=hook, option=ormsgpack.OPT_NON_STR_KEYS)
    module, name, value = fields[0], fields[1], fields[2]
    cls = _value_type(module, name)
    try:
        if code == jsonplus.EXT_CONSTRUCTOR_SINGLE_ARG:
            return cls(value)
        if code == jsonplus.EXT_CONSTRUCTOR_POS_ARGS:
            if (module, name) == ("langgraph.types", "Send") and len(value) == 3:
                return cls(value[0], value[1], timeout=value[2])
            return cls(*value)
        if code in (jsonplus.EXT_CONSTRUCTOR_KW_ARGS, jsonplus.EXT_PYDANTIC_V2):
            return cls(**value)
        if code == jsonplus.EXT_METHOD_SINGLE_ARG and (module, name, fields[3]) in SAFE_MSGPACK_METHODS:
            return getattr(cls, fields[3])(value)
    except Exception as exc:  # e.g. the model gained a required field since recording
        raise UntrustedResultType(f"the recorded {module}.{name} could not be rebuilt: {exc}") from exc
    raise UntrustedResultType(f"the recorded {module}.{name} uses an encoding replay does not rebuild ({code})")


def _value_type(module: str, name: str) -> Any:
    if module not in sys.modules:  # never import what a journal names
        raise UntrustedResultType(
            f"the recorded result type {module}.{name} is from a module this process has not imported; import it "
            "before replaying"
        )
    found = _lookup(f"{module}:{name}")
    if found is not None and (module, name) in SAFE_MSGPACK_TYPES:
        return found
    is_class = issubclass(type(found), type)
    if is_class and (
        hasattr(found, "model_validate")
        or dataclasses.is_dataclass(found)
        or issubclass(found, enum.Enum)
        or (issubclass(found, tuple) and hasattr(found, "_fields"))
    ):
        return found
    raise UntrustedResultType(
        f"the recorded result type {module}.{name} is not a pydantic model, dataclass, enum or named tuple there"
    )
