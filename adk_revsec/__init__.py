"""adk-revsec: RevSec for Google ADK agents.

Add one plugin to your ADK App: RevSec checks each tool call before it runs
(an MCP server's tool against that MCP server, the agent's own tools as the
agent's), what the user asks before it reaches the model, and what each tool
hands back before the model reads it; records what happened; and lists the
agent in your RevSec console with its models and tools.

    from google.adk.apps import App
    from adk_revsec import RevSecPlugin, revsec_mcp_toolset

    notes = revsec_mcp_toolset("notes", command="npx", args=["-y", "@acme/notes-mcp"])
    agent = LlmAgent(name="orders_agent", model="gemini-flash-latest", tools=[lookup_order, notes])
    app = App(name="orders_app", root_agent=agent, plugins=[RevSecPlugin()])

No AI gateway is needed. A team whose model calls go through the RevSec AI
gateway turns the prompt check here off: ``revsec.mcp.configure(check_prompts=False)``.

Set REVSEC_API_KEY and REVSEC_BASE_URL first (Customer accounts → New key, or Settings → SDK, in the console).
"""
from adk_revsec._version import __version__
from adk_revsec.mcp import note_mcp_server, revsec_mcp_toolset
from adk_revsec.plugin import RevSecPlugin

__all__ = ["RevSecPlugin", "revsec_mcp_toolset", "note_mcp_server", "__version__"]
