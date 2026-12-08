"""Framework adapters, installed by record()/replay() when the framework is importable."""

from __future__ import annotations

import importlib.util
import sys


def install_adapters() -> None:
    if importlib.util.find_spec("langchain_core") is None:
        return
    try:
        from agentreplay.adapters.langchain_tools import install_tool_adapter
    except ImportError as exc:  # without the adapter, replay would run every LangChain tool for real
        raise ImportError(
            "langchain-core is installed, and recording its tools needs langgraph-checkpoint: install "
            "agentreplay[langchain]"
        ) from exc
    install_tool_adapter()


def uninstall_adapters() -> None:
    adapter = sys.modules.get("agentreplay.adapters.langchain_tools")
    if adapter is not None:
        adapter.uninstall_tool_adapter()
