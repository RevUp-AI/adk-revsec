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

The note also says how the agent signs in to the server, by name only: the
header its key travels in (``headers=``, or the toolset's ``auth_scheme``
and ``auth_credential``), or the key variables a local server is started
with (``revsec.identity.mcp_sign_in``). Never a value. RevSecPlugin sends it
to RevSec with the server's tools, so the agent's page lists the sign-in
among its identities.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Optional, Sequence
from urllib.parse import urlsplit

from revsec._launch import package_from_launch

try:  # revsec-sdk 0.5.5 and later
    from revsec.identity import mcp_sign_in as _mcp_sign_in
except ImportError:  # an older SDK: calls are checked as before, the sign-in is not read
    _mcp_sign_in = None

logger = logging.getLogger("adk_revsec")

IDENTITY_ATTR = "_revsec_mcp_server"
SIGN_IN_ATTR = "_revsec_mcp_sign_in"
UNNAMED = "unnamed-mcp-server"
_SET = "set"                            # stands in for a value: only a header's name is ever read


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


def _word(value: Any) -> str:
    return str(getattr(value, "value", value) or "").strip().lower()


def _auth_headers(scheme: Any, credential: Any) -> "tuple[Dict[str, str], bool]":
    """What ADK's own sign-in settings say about how the key travels, as ADK sends it (``McpTool._get_headers``):
    (the header names, each with a stand-in or the scheme's first word, never the key; whether it is OAuth).
    Only the kind of credential, the scheme's word and header names are read. Anything else is not guessed."""
    named: Dict[str, str] = {}
    kind = _word(getattr(credential, "auth_type", None))
    oauth = kind in ("oauth2", "openidconnect") or _word(getattr(scheme, "type_", None)) in ("oauth2", "openidconnect")
    if oauth:
        named["Authorization"] = "Bearer"
    elif kind == "http":
        http = getattr(credential, "http", None)
        word = str(getattr(http, "scheme", "") or "").strip().split(" ", 1)[0]
        if word:
            named["Authorization"] = word.capitalize() if word.lower() in ("bearer", "basic") else _SET
        for extra in (getattr(http, "additional_headers", None) or {}):
            named[str(extra)] = _SET
    elif kind == "apikey" and _word(getattr(scheme, "in_", None)) == "header" and getattr(scheme, "name", None):
        named[str(scheme.name)] = _SET
    return named, oauth


def _sign_in(params: Any, scheme: Any = None, credential: Any = None) -> Optional[Dict[str, Any]]:
    """How the agent signs in to the server behind ADK connection settings, by name only: ``{"method", "names"}``,
    or None when nothing there reads as a sign-in. Never a value, and never in the way of building a toolset."""
    if _mcp_sign_in is None:
        return None
    try:
        named, oauth = _auth_headers(scheme, credential)
        headers = {**{str(k): v for k, v in (getattr(params, "headers", None) or {}).items()}, **named}
        server = getattr(params, "server_params", None) or params
        return _mcp_sign_in(headers=headers, env=getattr(server, "env", None), oauth=oauth)
    except Exception:  # noqa: BLE001 — ADK's layout changed: nothing is said
        return None


def note_mcp_server(toolset: Any, name: str) -> Any:
    """Note on an ``McpToolset`` you built yourself the name RevSec files its server under, and how the agent
    signs in to it (by name only). Returns the toolset."""
    manager = _manager(toolset)
    params = getattr(toolset, "_connection_params", None) or getattr(manager, "_connection_params", None)
    conn = _connection(params)
    ident = server_identity(name, url=conn.get("url"), command=conn.get("command"), args=conn.get("args"))
    sign_in = _sign_in(params, getattr(toolset, "_auth_scheme", None), getattr(toolset, "_auth_credential", None))
    for target in (toolset, manager):
        if target is not None:
            setattr(target, IDENTITY_ATTR, ident)
            setattr(target, SIGN_IN_ATTR, sign_in)
    return toolset


def sign_in_of(tool: Any) -> Optional[Dict[str, Any]]:
    """How the agent signs in to the server an ADK MCP tool (or toolset) reaches, by name only: what was noted,
    else what ADK keeps of its connection. None when nothing reads as a sign-in."""
    manager = _manager(tool)
    if hasattr(manager, SIGN_IN_ATTR):
        return getattr(manager, SIGN_IN_ATTR)
    config = getattr(getattr(tool, "_credentials_manager", None), "_auth_config", None)
    return _sign_in(getattr(manager, "_connection_params", None), getattr(config, "auth_scheme", None),
                    getattr(config, "raw_auth_credential", None))


def revsec_mcp_toolset(name: str, *, url: Optional[str] = None, command: Optional[str] = None,
                       args: Optional[Sequence[str]] = None, env: Optional[Mapping[str, str]] = None,
                       cwd: Optional[str] = None, headers: Optional[Mapping[str, str]] = None,
                       **toolset_kwargs: Any) -> Any:
    """An ADK ``McpToolset`` for one MCP server, noted with its name: ``url=`` for a remote server (streamable
    HTTP, with ``headers=`` when it takes a key in a header), ``command=`` and ``args=`` for a local one (stdio).
    Other keyword arguments, such as ``auth_scheme=`` and ``auth_credential=``, go to ``McpToolset``."""
    from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams, StreamableHTTPConnectionParams
    from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
    from mcp import StdioServerParameters
    if bool(url) == bool(command):
        raise ValueError("give url= for a remote MCP server or command= for a local one")
    if headers and not url:
        raise ValueError("headers= goes with url=: a local MCP server takes its keys in env=")
    if url:
        params: Any = StreamableHTTPConnectionParams(url=str(url), headers=dict(headers) if headers else None)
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
