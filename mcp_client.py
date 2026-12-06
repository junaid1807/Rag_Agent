from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
import os
import sys
from pathlib import Path

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

PROJECT_ROOT = Path(__file__).resolve().parent
MCP_SERVER_PATH = PROJECT_ROOT / "mcp_server.py"
MCP_SERVER_NAME = "rag_research"
SERVER_ENVIRONMENT_KEYS = (
    "PATH",
    "SYSTEMROOT",
    "WINDIR",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "HOME",
    "APPDATA",
    "LOCALAPPDATA",
    "HF_HOME",
    "HF_HUB_CACHE",
    "TRANSFORMERS_CACHE",
    "SENTENCE_TRANSFORMERS_HOME",
)
EXPECTED_TOOL_NAMES = frozenset(
    {
        "rag_knowledge_base",
        "web_search",
        "arxiv_search",
        "wikipedia_search",
    }
)


def _mcp_server_environment() -> dict[str, str]:
    return {
        name: os.environ[name]
        for name in SERVER_ENVIRONMENT_KEYS
        if name in os.environ
    }


def _create_mcp_client() -> MultiServerMCPClient:
    client = MultiServerMCPClient(
        {
            MCP_SERVER_NAME: {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(MCP_SERVER_PATH)],
                "env": _mcp_server_environment(),
            }
        }
    )
    return client


@asynccontextmanager
async def mcp_tools_session() -> AsyncGenerator[list[BaseTool], None]:
    """Keep the MCP server session alive while its tools are being used."""
    client = _create_mcp_client()
    async with client.session(MCP_SERVER_NAME) as session:
        tools = await load_mcp_tools(session)
        actual_tool_names = {tool.name for tool in tools}
        if actual_tool_names != EXPECTED_TOOL_NAMES:
            missing = sorted(EXPECTED_TOOL_NAMES - actual_tool_names)
            unexpected = sorted(actual_tool_names - EXPECTED_TOOL_NAMES)
            raise RuntimeError(
                f"MCP tool registration mismatch; missing={missing}, "
                f"unexpected={unexpected}"
            )
        yield tools
