"""MCP servers that RevSec recognises, for Google ADK.

ADK keeps an MCP server's tools in an ``McpToolset`` and its connection
settings (an address, or the command a local server runs) on the toolset's
session manager. RevSec files an MCP server under its name and that address or
package, so each call is checked against that server (its approval, its
policies, its known vulnerabilities) and attaches to the record RevSec already
has for it.

Build the toolset with ``revsec_mcp_toolset`` and its name is noted on it:

    from adk_revsec import revsec_mcp_toolset

    github = revsec_mcp_toolset("github", url="https://api.githubcopilot.com/mcp/")
    notes = revsec_mcp_toolset("notes", command="npx", args=["-y", "@acme/notes-mcp"])

An ``McpToolset`` you build yourself works too: note it with
``note_mcp_server(toolset, "github")``. Without a note, RevSec uses the
package a local server runs, or a remote server's host, as its name.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Optional, Sequence
from urllib.parse import urlsplit

from revsec._launch import package_from_launch

logger = logging.getLogger("adk_revsec")

IDENTITY_ATTR = "_revsec_mcp_server"
UNNAMED = "unnamed-mcp-server"


def server_identity(name: Optional[str], *, url: Optional[str] = None, command: Optional[str] = None,
                    args: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """How RevSec recognises a server: its name, and its address when remote or the package a runner starts when
    local (never the launch's other arguments, which can carry tokens)."""
    ident: Dict[str, Any] = {}
    package = None
    if url:
        ident.update(server_url=str(url), transport="remote")
    elif command:
        ident["transport"] = "stdio"
        package = package_from_launch(str(command), [str(a) for a in (args or [])])
        if package:
            ident["package"] = package
    fallback = package or (urlsplit(str(url)).hostname if url else None)
    ident["server"] = name or fallback or UNNAMED
    return ident


def _connection(params: Any) -> Dict[str, Any]:
    """The address or launch of ADK connection settings (stdio, SSE or streamable HTTP)."""
    if params is None:
        return {}
    url = getattr(params, "url", None)
    if url:
        return {"url": str(url)}
    server = getattr(params, "server_params", None) or params     # StdioConnectionParams, or the server params
    command = getattr(server, "command", None)
    if command:
        return {"command": str(command), "args": [str(a) for a in (getattr(server, "args", None) or [])]}
    return {}


def _manager(obj: Any) -> Any:
    return getattr(obj, "_mcp_session_manager", None)


def note_mcp_server(toolset: Any, name: str) -> Any:
    """Note on an ``McpToolset`` you built yourself the name RevSec files its server under. Returns the toolset."""
    conn = _connection(getattr(toolset, "_connection_params", None) or
                       getattr(_manager(toolset), "_connection_params", None))
    ident = server_identity(name, url=conn.get("url"), command=conn.get("command"), args=conn.get("args"))
    manager = _manager(toolset)
    for target in (toolset, manager):
        if target is not None:
            setattr(target, IDENTITY_ATTR, ident)
    return toolset


def revsec_mcp_toolset(name: str, *, url: Optional[str] = None, command: Optional[str] = None,
                       args: Optional[Sequence[str]] = None, env: Optional[Mapping[str, str]] = None,
                       cwd: Optional[str] = None, **toolset_kwargs: Any) -> Any:
    """An ADK ``McpToolset`` for one MCP server, noted with its name: ``url=`` for a remote server (streamable
    HTTP), ``command=`` and ``args=`` for a local one (stdio). Other keyword arguments go to ``McpToolset``."""
    from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams, StreamableHTTPConnectionParams
    from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
    from mcp import StdioServerParameters
    if bool(url) == bool(command):
        raise ValueError("give url= for a remote MCP server or command= for a local one")
    if url:
        params: Any = StreamableHTTPConnectionParams(url=str(url))
    else:
        params = StdioConnectionParams(server_params=StdioServerParameters(
            command=str(command), args=[str(a) for a in (args or [])],
            env=dict(env) if env is not None else None, cwd=cwd))
    return note_mcp_server(McpToolset(connection_params=params, **toolset_kwargs), name)


_warned: set = set()


def identity_of(tool: Any) -> Dict[str, Any]:
    """The server an ADK MCP tool reaches, for RevSec: the noted name, else what ADK keeps of its connection, else
    an unnamed server (warned once per server)."""
    manager = _manager(tool)
    noted = getattr(manager, IDENTITY_ATTR, None)
    if isinstance(noted, dict) and noted.get("server"):
        return noted
    try:
        conn = _connection(getattr(manager, "_connection_params", None))
    except Exception:  # noqa: BLE001 — ADK's private layout changed: an unnamed server
        conn = {}
    ident = server_identity(None, url=conn.get("url"), command=conn.get("command"), args=conn.get("args"))
    if ident["server"] == UNNAMED and id(manager) not in _warned:
        _warned.add(id(manager))
        logger.warning("RevSec could not tell which MCP server tool %r belongs to; build its toolset with "
                       "adk_revsec.revsec_mcp_toolset(name, ...) so RevSec checks it against that server.",
                       getattr(tool, "name", "?"))
    return ident
