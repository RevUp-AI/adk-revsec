"""RevSecPlugin: RevSec checks for every agent an ADK App runs.

What it does, with nothing else to change in the agents:

  * each tool call is checked by RevSec before it runs. A call to an MCP
    server's tool is checked against that MCP server; a call to one of the
    agent's own tools is checked as the agent's, against its hold and its
    tool-call policies. A blocked call never runs; the model gets a tool
    response saying why;
  * what the user asks is checked before the run starts, and what each tool
    hands back is checked before the model reads it, with RevSec's Model
    Security check (instructions aimed at the model, secrets, personal data).
    A stopped request never reaches the model or the session; a stopped tool
    result is replaced with one saying it was withheld;
  * the agent is put in RevSec's agent registry on its first request, with
    its models and tools;
  * RevSec is told which tools each MCP server offers (name, description and
    parameters, as the server lists them) and how the agent signs in to the
    server, by name only: the header its key travels in, never the key. That
    lets RevSec notice a tool that changed after approval, and list the
    sign-in among the agent's identities.

    from google.adk.apps import App
    from adk_revsec import RevSecPlugin

    app = App(name="orders_app", root_agent=agent, plugins=[RevSecPlugin()])

No AI gateway is needed. If your model calls go through the RevSec AI gateway,
turn the prompt check here off with ``revsec.mcp.configure(check_prompts=False)``.
"""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from typing import Any, Dict, Iterable, List, Optional, Tuple

from google.adk.plugins.base_plugin import BasePlugin
from google.genai import types
from revsec import agent as _agent
from revsec import checks as _checks
from revsec import mcp as _mcp
from revsec import tools as _tools

from adk_revsec._version import __version__
from adk_revsec.mcp import _manager, identity_of, sign_in_of

try:  # revsec-sdk 0.5.5 and later
    from revsec import toolset as _toolset
except ImportError:  # an older SDK: calls are checked as before, the tool list is not sent
    _toolset = None

logger = logging.getLogger("adk_revsec")

INTEGRATION = f"adk-revsec/{__version__}"
FRAMEWORK = "google_adk"                # RevSec's name for Google ADK in its framework registry
# An ADK session id becomes its RevSec session id (a UUID), so the calls in one conversation show as one chain in the
# Activity Explorer.
_SESSION_NAMESPACE = uuid.UUID("5c1f0a7e-2d3b-4e6a-9f80-a1b2c3d4e5f6")
# What stays in the session in place of a request RevSec stopped (the request itself is never stored).
WITHHELD_PROMPT = "[Prompt withheld by RevSec]"


def _text_of_content(content: Any) -> str:
    """The text parts of a ``types.Content`` (function calls, responses and files are left out)."""
    parts = getattr(content, "parts", None) or ()
    return "\n".join(p.text for p in parts if isinstance(getattr(p, "text", None), str) and p.text.strip())


def _text_of_result(result: Any) -> str:
    """What a tool handed back, as text: an MCP result's text items (else its structured content), else the whole
    response as JSON."""
    if not isinstance(result, dict):
        return "" if result is None else str(result)
    items = result.get("content")
    if isinstance(items, list):
        texts = [i.get("text") for i in items if isinstance(i, dict) and isinstance(i.get("text"), str)]
        if any(t.strip() for t in texts):
            return "\n".join(t for t in texts if t.strip())
        structured = result.get("structuredContent")
        if structured is not None:
            return json.dumps(structured, ensure_ascii=False, default=str)
    try:
        return json.dumps(result, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(result)


def _model_name(agent: Any) -> Optional[str]:
    model = getattr(agent, "model", None)
    if isinstance(model, str):
        return model or None
    name = getattr(model, "model", None)
    return str(name) if name else None


def _agents(root: Any) -> Iterable[Any]:
    """The root agent and every sub-agent under it."""
    seen, stack = set(), [root]
    while stack:
        a = stack.pop()
        if a is None or id(a) in seen:
            continue
        seen.add(id(a))
        yield a
        stack.extend(getattr(a, "sub_agents", None) or ())


def _is_mcp(tool: Any) -> bool:
    """An MCP server's tool (ADK's MCP support is an optional extra: without it, no tool is one)."""
    try:
        from google.adk.tools.mcp_tool.mcp_tool import McpTool
    except ImportError:
        return False
    return isinstance(tool, McpTool)


def _tool_names(agent: Any) -> List[str]:
    """The agent's own tools by name (functions and tools); toolsets list theirs only once connected, so are
    left out."""
    names = []
    for t in getattr(agent, "tools", None) or ():
        name = getattr(t, "name", None) or (getattr(t, "__name__", None) if callable(t) else None)
        if isinstance(name, str) and name:
            names.append(name)
    return names


class RevSecPlugin(BasePlugin):
    """Checks each request, tool call and tool result with RevSec and registers the agent.

    Args:
        agent_name: the agent's name in RevSec (one per agent; registering again updates the same agent).
            Default: the root agent's name.
        api_key: a RevSec SDK key. Default: the REVSEC_API_KEY environment variable.
        base_url: your RevSec address ending in /fcc. Default: REVSEC_BASE_URL. Leave both out if you already
            called ``revsec.mcp.configure()``.
        register: put the agent in RevSec's registry on its first request.
        description, owner_email, environment, customer_facing: shown on the agent in RevSec (customer_facing
            also feeds its setup rating).
        on_block: "message" (default) tells the model, or the user for a stopped request, why; "raise" stops the
            run instead: ADK raises its ``RuntimeError`` with ``revsec.RevsecBlocked`` as the cause (``__cause__``).
            A tool result RevSec stops is always withheld.
        name: the plugin's name in the App (ADK's plugin names are unique per App).
    """

    def __init__(
        self,
        *,
        agent_name: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        register: bool = True,
        description: Optional[str] = None,
        owner_email: Optional[str] = None,
        environment: Optional[str] = None,
        customer_facing: Optional[bool] = None,
        on_block: str = "message",
        name: str = "revsec",
    ) -> None:
        super().__init__(name=name)
        if agent_name is not None and not agent_name.strip():
            raise ValueError("agent_name, when given, is the agent's name in RevSec and can't be blank")
        if on_block not in ("message", "raise"):
            raise ValueError("on_block must be 'message' or 'raise'")
        key = api_key or (None if _mcp._config.api_key else os.environ.get("REVSEC_API_KEY"))
        if key or base_url:
            if not (key or _mcp._config.api_key):
                raise ValueError("RevSec key not set: pass api_key= or set REVSEC_API_KEY")
            _mcp.configure(api_key=key or _mcp._config.api_key, base_url=base_url)
        elif not _mcp._config.api_key:
            raise ValueError("RevSec key not set: pass api_key= or set REVSEC_API_KEY "
                             "(Customer accounts → New key, or Settings → SDK, in the RevSec console issues one)")
        self.agent_name = agent_name.strip() if agent_name else None
        self.on_block = on_block
        self._registered = not register
        self._profile = {"description": description, "owner_email": owner_email, "environment": environment}
        self._customer_facing = customer_facing
        self.agent_id: Optional[str] = None
        self.agent_status: Optional[str] = None
        self._stopped: Dict[str, str] = {}                 # invocation id → the reply for a stopped request
        # What a checked call needs after it runs, by its function call id (calls of one turn can run concurrently)
        self._pending: Dict[str, Tuple[Optional[int], float, bool]] = {}

    # ── registration ──────────────────────────────────────────────────────

    async def aregister_agent(self, root_agent: Any = None, *, models: Optional[List[str]] = None,
                              tools: Optional[List[str]] = None) -> Optional[str]:
        """Put the agent in RevSec's registry now (the plugin otherwise does it on the first request). Returns its
        id, or None when RevSec refused or could not be reached: that is logged as an error and its calls are
        still checked, without the agent."""
        self._registered = True
        if root_agent is not None:
            everyone = list(_agents(root_agent))
            models = models if models is not None else sorted({m for m in map(_model_name, everyone) if m})
            tools = tools if tools is not None else sorted({t for a in everyone for t in _tool_names(a)})
            self.agent_name = self.agent_name or getattr(root_agent, "name", None)
        if not self.agent_name:
            logger.error("RevSec did not register the agent: no agent_name and no root agent to name it after.")
            return None
        try:
            me = await _agent.aregister(
                name=self.agent_name, framework=FRAMEWORK, models=[m for m in models or [] if m],
                tools=[t for t in tools or [] if t], tags={"integration": INTEGRATION},
                customer_facing=self._customer_facing, **{k: v for k, v in self._profile.items() if v})
        except _agent.RegistrationFailed as e:
            logger.error("RevSec did not register agent %r: %s. Its calls are still checked, but agent-level "
                         "rules can't apply to it.", self.agent_name, e)
            return None
        self.agent_id, self.agent_status = me.agent_id, me.status
        return self.agent_id

    @staticmethod
    def _session_of(ctx: Any) -> Optional[str]:
        session = getattr(ctx, "session", None)
        sid = getattr(session, "id", None)
        return str(uuid.uuid5(_SESSION_NAMESPACE, str(sid))) if sid else None

    # ── the request, before the run ───────────────────────────────────────

    async def on_user_message_callback(self, *, invocation_context: Any, user_message: types.Content
                                       ) -> Optional[types.Content]:
        root = getattr(invocation_context, "agent", None)
        if not self._registered:
            await self.aregister_agent(root)
        if not (_mcp._config.enabled and _mcp._config.check_prompts):
            return None
        prompt = _text_of_content(user_message)
        if not prompt.strip():
            return None
        verdict = await _checks.check_prompt(prompt, agent_id=self.agent_id, model=_model_name(root),
                                             session_id=self._session_of(invocation_context))
        if verdict.allowed:
            return None
        if self.on_block == "raise":
            raise _mcp.RevsecBlocked(verdict.as_decision())
        why = (verdict.reason or verdict.rule_name or "a RevSec policy").rstrip(". ")
        # The request never reaches the model or the session: a placeholder stands in its place, and the run ends
        # with the reply before the model is called (before_run_callback).
        self._stopped[invocation_context.invocation_id] = (f"Blocked by RevSec: {why}. "
                                                           "This request was not sent to the model.")
        return types.Content(role="user", parts=[types.Part(text=WITHHELD_PROMPT)])

    async def before_run_callback(self, *, invocation_context: Any) -> Optional[types.Content]:
        reply = self._stopped.pop(getattr(invocation_context, "invocation_id", None), None)
        if reply:
            return types.Content(role="model", parts=[types.Part(text=reply)])
        return None

    # ── the agent's MCP servers, before each model call ───────────────────

    async def before_model_callback(self, *, callback_context: Any, llm_request: Any) -> None:
        """Tell RevSec what each MCP server's tools are, as this agent was given them, and how the agent signs in
        to the server (by name only). Sent once for each server, then again only when they change
        (``revsec.toolset``). The model call goes ahead unchanged: this never raises and never answers for it."""
        if _toolset is None:
            return None
        try:
            offered: Dict[int, Tuple[Any, List[Any]]] = {}
            for tool in list((getattr(llm_request, "tools_dict", None) or {}).values()):
                if _is_mcp(tool):
                    raw = getattr(tool, "raw_mcp_tool", None)
                    listed = raw if raw is not None else {"name": str(getattr(tool, "name", "") or "")}
                    offered.setdefault(id(_manager(tool)), (tool, []))[1].append(listed)
            for tool, listed in offered.values():
                ident = identity_of(tool)
                await _toolset.report(server=ident["server"], tools=listed, server_url=ident.get("server_url"),
                                      package=ident.get("package"), transport=ident.get("transport"),
                                      agent_id=self.agent_id, sign_in=sign_in_of(tool))
        except Exception as e:  # noqa: BLE001
            logger.warning("RevSec was not told which tools the agent's MCP servers offer: %s", e)
        return None

    # ── tool calls ────────────────────────────────────────────────────────

    def _blocked(self, decision: Any) -> Dict[str, Any]:
        if self.on_block == "raise":
            raise _mcp.RevsecBlocked(decision)
        reason = decision.reason or f"policy '{decision.policy_name or 'unnamed'}'"
        return {"error": f"Blocked by RevSec: {reason}"}

    async def before_tool_callback(self, *, tool: Any, tool_args: Dict[str, Any], tool_context: Any
                                   ) -> Optional[Dict[str, Any]]:
        name = str(getattr(tool, "name", "") or "")
        args = dict(tool_args or {})
        session = self._session_of(tool_context)
        call_id = str(getattr(tool_context, "function_call_id", None) or id(tool_context))
        if not _is_mcp(tool):
            # One of the agent's own tools: checked as the agent's, never as an MCP server's.
            decision = await _tools.evaluate(tool=name, args=args, agent_id=self.agent_id, session_id=session)
            if not decision.allowed and not decision.soft_launch_only:
                return self._blocked(decision)
            data = await _tools.scan_args(tool=name, args=args, agent_id=self.agent_id)
            if data is not None:
                return self._blocked(data)
            self._pending[call_id] = (None, time.perf_counter(), False)
            return None
        ident = identity_of(tool)
        raw = getattr(tool, "raw_mcp_tool", None)
        server, mcp_tool = ident["server"], getattr(raw, "name", None) or name
        extra = {k: ident[k] for k in ("server_url", "package", "transport") if ident.get(k)}
        decision = await _mcp.evaluate(server=server, tool=mcp_tool, args=args, agent_id=self.agent_id,
                                       tool_input_redacted=_mcp._redact_payload(args), session_id=session, **extra)
        if not decision.allowed and not decision.soft_launch_only:
            await _mcp.record_outcome(event_id=decision.event_id, outcome="blocked", response_latency_ms=0)
            return self._blocked(decision)
        try:            # what the tool sends out, with revsec.mcp.configure(dlp=True)
            await _mcp._egress_dlp_gate(kwargs=args, server=server, tool=mcp_tool, agent_id=self.agent_id,
                                        api_key=None, event_id=decision.event_id)
        except _mcp.RevsecBlocked as blocked:
            return self._blocked(blocked.decision)
        self._pending[call_id] = (decision.event_id, time.perf_counter(), True)
        return None

    async def after_tool_callback(self, *, tool: Any, tool_args: Dict[str, Any], tool_context: Any,
                                  result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        call_id = str(getattr(tool_context, "function_call_id", None) or id(tool_context))
        pending = self._pending.pop(call_id, None)
        if pending is None:
            return None                          # never ran (stopped here or by another plugin)
        event_id, started, is_mcp = pending
        failed = isinstance(result, dict) and bool(result.get("isError"))
        if is_mcp:
            await _mcp.record_outcome(
                event_id=event_id, outcome="error" if failed else "success",
                response_latency_ms=int((time.perf_counter() - started) * 1000),
                response_size_bytes=len(json.dumps(result, default=str).encode("utf-8")) if result else None)
        if failed or not (_mcp._config.enabled and _mcp._config.check_tool_results):
            return None
        text = _text_of_result(result)
        if not text.strip():
            return None
        verdict = await _checks.check_tool_result(text, tool=str(getattr(tool, "name", "") or ""),
                                                  agent_id=self.agent_id, session_id=self._session_of(tool_context))
        if not verdict.allowed:
            return {"error": verdict.withheld_text("tool result")}
        return None

    async def on_tool_error_callback(self, *, tool: Any, tool_args: Dict[str, Any], tool_context: Any,
                                     error: Exception) -> Optional[Dict[str, Any]]:
        call_id = str(getattr(tool_context, "function_call_id", None) or id(tool_context))
        pending = self._pending.pop(call_id, None)
        if pending and pending[2]:
            event_id, started, _ = pending
            await _mcp.record_outcome(event_id=event_id, outcome="error",
                                      response_latency_ms=int((time.perf_counter() - started) * 1000))
        return None
