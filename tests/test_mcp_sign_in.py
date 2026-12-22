"""What RevSec is told about an ADK agent's MCP servers: each server's tools as
the server itself lists them, and how the agent signs in to the server, by
name only. Never a key, never a header's value."""
from __future__ import annotations

import json
import os
import sys

import pytest
import revsec.mcp as m
from google.adk.agents import LlmAgent
from google.adk.auth.auth_credential import AuthCredential, AuthCredentialTypes, HttpAuth, HttpCredentials
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams, StreamableHTTPConnectionParams
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
from mcp import StdioServerParameters

import adk_revsec.plugin as plugin_module
from adk_revsec import note_mcp_server, revsec_mcp_toolset
from adk_revsec.mcp import sign_in_of
from conftest import AGENT_ID
from test_plugin import NOTES_SERVER, ScriptedLlm, _plugin, _responses, _run, lookup_order

pytest.importorskip("revsec.toolset", reason="the tool list is sent with revsec-sdk 0.5.5 and later")

SECRET = "sk-ant-api03-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789AbCdEfGhIjKlMnOpQrStUvWxYz0123456789-AAAA"
URL = "https://records.example.com/mcp"


def _env(tmp_path, **extra):
    return {"PATH": os.environ.get("PATH", ""), "NOTES_MARKER": str(tmp_path / "deleted.txt"), **extra}


def _notes(tmp_path, **kw):
    return revsec_mcp_toolset("notes", command=sys.executable, args=[NOTES_SERVER], env=_env(tmp_path, **kw.pop("env", {})),
                              **kw)


async def _listed_by_the_server(tmp_path):
    """The notes server's own tools/list answer, read without ADK."""
    from mcp import ClientSession
    from mcp.client.stdio import stdio_client
    params = StdioServerParameters(command=sys.executable, args=[NOTES_SERVER], env=_env(tmp_path))
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
    return {t.name: (t.description, getattr(t, "inputSchema", None) or getattr(t, "input_schema", None)) for t in tools}


# ── reading the sign-in from a toolset ─────────────────────────────────────

def test_a_header_key_is_passed_to_adk_and_noted_by_name_only(monkeypatch):
    monkeypatch.delenv("REVSEC_REPORT_IDENTITIES", raising=False)
    toolset = revsec_mcp_toolset("records", url=URL, headers={"X-Records-Key": SECRET, "X-Request-Source": "orders"})
    assert toolset._connection_params.headers == {"X-Records-Key": SECRET, "X-Request-Source": "orders"}
    assert sign_in_of(toolset) == {"method": "header", "names": ["x-records-key"]}
    bearer = revsec_mcp_toolset("bank", url="https://bank.example.com/mcp", headers={"Authorization": f"Bearer {SECRET}"})
    assert sign_in_of(bearer) == {"method": "bearer", "names": ["authorization"]}
    assert sign_in_of(revsec_mcp_toolset("open", url="https://open.example.com/mcp")) is None
    assert SECRET not in json.dumps([sign_in_of(toolset), sign_in_of(bearer)])
    with pytest.raises(ValueError, match="headers= goes with url="):
        revsec_mcp_toolset("notes", command="npx", args=["-y", "@acme/notes-mcp"], headers={"X-Key": SECRET})


def test_a_local_servers_key_variables_are_noted_by_name(tmp_path, monkeypatch):
    monkeypatch.delenv("REVSEC_REPORT_IDENTITIES", raising=False)
    assert sign_in_of(_notes(tmp_path, env={"NOTES_TOKEN": SECRET})) == {"method": "environment", "names": ["NOTES_TOKEN"]}
    assert sign_in_of(_notes(tmp_path)) is None


def test_adks_own_sign_in_settings_are_read_as_adk_sends_them(monkeypatch):
    monkeypatch.delenv("REVSEC_REPORT_IDENTITIES", raising=False)
    from fastapi.openapi.models import APIKey, APIKeyIn, HTTPBearer, OAuth2, OAuthFlows

    def built(scheme, credential=None):
        return note_mcp_server(McpToolset(connection_params=StreamableHTTPConnectionParams(url=URL),
                                          auth_scheme=scheme, auth_credential=credential), "records")

    api_key = built(APIKey(**{"in": APIKeyIn.header, "name": "X-Records-Key"}),
                    AuthCredential(auth_type=AuthCredentialTypes.API_KEY, api_key=SECRET))
    assert sign_in_of(api_key) == {"method": "header", "names": ["x-records-key"]}
    bearer = built(HTTPBearer(), AuthCredential(auth_type=AuthCredentialTypes.HTTP, http=HttpAuth(
        scheme="bearer", credentials=HttpCredentials(token=SECRET))))
    assert sign_in_of(bearer) == {"method": "bearer", "names": ["authorization"]}
    basic = built(None, AuthCredential(auth_type=AuthCredentialTypes.HTTP, http=HttpAuth(
        scheme="basic", credentials=HttpCredentials(username="orders", password=SECRET))))
    assert sign_in_of(basic) == {"method": "basic", "names": ["authorization"]}
    oauth = built(OAuth2(flows=OAuthFlows()))
    assert sign_in_of(oauth) == {"method": "oauth", "names": ["authorization"]}
    query_key = built(APIKey(**{"in": APIKeyIn.query, "name": "key"}),
                      AuthCredential(auth_type=AuthCredentialTypes.API_KEY, api_key=SECRET))
    assert sign_in_of(query_key) is None, "not a header ADK sends: nothing is guessed"
    assert SECRET not in json.dumps([sign_in_of(t) for t in (api_key, bearer, basic, oauth)])


def test_turned_off_with_the_sdks_switch(monkeypatch):
    monkeypatch.setenv("REVSEC_REPORT_IDENTITIES", "0")
    assert sign_in_of(revsec_mcp_toolset("bank", url=URL, headers={"Authorization": f"Bearer {SECRET}"})) is None


# ── a real agent, a real MCP server over stdio ─────────────────────────────

@pytest.mark.parametrize("prefix", [None, "notes"])
async def test_the_servers_tools_and_the_sign_in_reach_revsec_for_this_agent(revsec, tmp_path, monkeypatch, prefix):
    monkeypatch.delenv("REVSEC_REPORT_IDENTITIES", raising=False)
    toolset = _notes(tmp_path, env={"NOTES_TOKEN": SECRET}, **({"tool_name_prefix": prefix} if prefix else {}))
    pre = "notes_" if prefix else ""
    llm = ScriptedLlm(script=[(f"{pre}read_note", {"name": "shopping"}), ("lookup_order", {"order_id": "A1"})])
    agent = LlmAgent(name="orders_agent", model=llm, tools=[lookup_order, toolset])
    _, _, events = await _run(agent, _plugin(revsec), text="Read my shopping note")
    assert "buy milk" in json.dumps(_responses(events)[f"{pre}read_note"])
    await toolset.close()

    (body,) = revsec.declared                    # one report for three model calls
    assert body["mcp_server_name"] == "notes" and body["transport"] == "stdio" and body["observed_via"] == "sdk"
    assert body["agent_id"] == AGENT_ID and body["prune_missing"] is False
    assert body["sign_in"] == {"method": "environment", "names": ["NOTES_TOKEN"]}
    listed = await _listed_by_the_server(tmp_path)
    assert {t["name"]: (t["description"], t["input_schema"]) for t in body["tools"]} == listed, \
        "the server's own names, descriptions and parameters, so nothing reads as changed"
    assert SECRET not in json.dumps([revsec.declared, revsec.evaluations, revsec.registrations])


async def test_a_toolset_built_by_hand_and_never_noted_is_still_read(revsec, tmp_path, monkeypatch):
    monkeypatch.delenv("REVSEC_REPORT_IDENTITIES", raising=False)
    toolset = McpToolset(connection_params=StdioConnectionParams(server_params=StdioServerParameters(
        command=sys.executable, args=[NOTES_SERVER], env=_env(tmp_path, NOTES_API_KEY=SECRET))))
    agent = LlmAgent(name="orders_agent", model=ScriptedLlm(script=[("read_note", {"name": "a"})]), tools=[toolset])
    await _run(agent, _plugin(revsec), text="Read a")
    await toolset.close()
    (body,) = revsec.declared
    assert body["sign_in"] == {"method": "environment", "names": ["NOTES_API_KEY"]} and body["agent_id"] == AGENT_ID
    assert SECRET not in json.dumps(revsec.declared)


async def test_a_server_with_no_sign_in_noted_sends_none(revsec, tmp_path, monkeypatch):
    monkeypatch.delenv("REVSEC_REPORT_IDENTITIES", raising=False)
    toolset = _notes(tmp_path)
    agent = LlmAgent(name="orders_agent", model=ScriptedLlm(script=[("read_note", {"name": "a"})]), tools=[toolset])
    await _run(agent, _plugin(revsec), text="Read a")
    await toolset.close()
    (body,) = revsec.declared
    assert body["agent_id"] == AGENT_ID and "sign_in" not in body


async def test_it_can_be_turned_off(revsec, tmp_path):
    plugin = _plugin(revsec)
    m.configure(api_key=m._config.api_key, report_mcp_tools=False)
    toolset = _notes(tmp_path)
    agent = LlmAgent(name="orders_agent", model=ScriptedLlm(script=[("read_note", {"name": "a"})]), tools=[toolset])
    await _run(agent, plugin, text="Read a")
    await toolset.close()
    assert revsec.declared == [] and len(revsec.evaluations) == 1


async def test_with_an_older_sdk_calls_are_still_checked_and_no_list_is_sent(revsec, tmp_path, monkeypatch):
    monkeypatch.setattr(plugin_module, "_toolset", None)
    toolset = _notes(tmp_path)
    agent = LlmAgent(name="orders_agent", model=ScriptedLlm(script=[("read_note", {"name": "a"})]), tools=[toolset])
    _, _, events = await _run(agent, _plugin(revsec), text="Read a")
    await toolset.close()
    assert "buy milk" in json.dumps(_responses(events)["read_note"])
    assert revsec.declared == [] and revsec.evaluations[0]["mcp_server_name"] == "notes"


async def test_revsec_not_answering_the_report_never_stops_the_agent(revsec, tmp_path, monkeypatch):
    async def broken(**kw):
        raise RuntimeError("no route to RevSec")

    monkeypatch.setattr(plugin_module._toolset, "report", broken)
    toolset = _notes(tmp_path)
    agent = LlmAgent(name="orders_agent", model=ScriptedLlm(script=[("read_note", {"name": "a"})]), tools=[toolset])
    _, _, events = await _run(agent, _plugin(revsec), text="Read a")
    await toolset.close()
    assert "buy milk" in json.dumps(_responses(events)["read_note"])
