"""Framework adapters, installed by record()/replay() when the framework is importable."""

from __future__ import annotations

import importlib.util
import sys
import warnings


def install_adapters() -> None:
    if importlib.util.find_spec("langchain_core") is None:
        return
    try:
        from agentreplay.adapters.langchain_tools import install_tool_adapter
    except ImportError:
        warnings.warn(
            "langchain-core is installed but langgraph-checkpoint is not, so LangChain tool calls are not journaled "
            "and run for real on replay; install agentreplay[langchain]",
            stacklevel=4,
        )
        return
    install_tool_adapter()


def uninstall_adapters() -> None:
    adapter = sys.modules.get("agentreplay.adapters.langchain_tools")
    if adapter is not None:
        adapter.uninstall_tool_adapter()
