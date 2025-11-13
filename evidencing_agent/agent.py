from typing import AsyncGenerator
from google.adk.agents import BaseAgent, Agent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.genai.types import Content, Part

from .sub_agents.triage.agent import triage_agent, TriageResult
from .sub_agents.evidencing_workflow.agent import evidencing_workflow_agent
from .sub_agents.chitchat.agent import chitchat_agent

# --- The Presentation Agent (UPGRADED with Citation Capability) ---
final_presentation_agent = Agent(
    name="FinalPresentationAgent",
    model="gemini-2.5-flash",
    instruction="""
    You are the final spokesperson for the evidencing system. Your job is to present a concise,
    confident summary of the findings to the user, including citations.

    1.  Start by clearly stating if the claim was supported, based on the Auditor's conclusion.
    2.  Then, write a brief summary based on the 'Key points from Auditor's reasoning'.
    3.  Crucially, you MUST add back the original source citations (e.g., `[source: doc1_relevant.txt]`, `[source: www.example.com]`) to your summary. Use the 'Full Synthesized Text with Citations' as your reference to find the correct sources for each point you make.

    Original Claim: "{unpacked_claim}"
    Auditor's Conclusion (is_supported): {audit_is_supported}
    Key points from Auditor's reasoning: "{audit_reasoning}"
    Full Synthesized Text with Citations (for finding sources): "{synthesized_text}"
    """,
)


# --- The Root Orchestrator Agent ---
class EvidencingCoordinator(BaseAgent):
    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        # Run triage and yield the event to commit the state
        async for event in triage_agent.run_async(ctx):
            yield event

        # Robustly check the triage result
        triage_result = ctx.session.state.get("triage_result")
        intent = "chitchat"
        if isinstance(triage_result, TriageResult):
            intent = triage_result.intent
        elif isinstance(triage_result, dict):
            intent = triage_result.get("intent", "chitchat")

        # Route to the correct workflow
        if intent == "evidencing_request":
            # Yield events from the main workflow to pass state between agents
            async for event in evidencing_workflow_agent.run_async(ctx):
                yield event
            # Run the final presentation agent for the clean summary
            async for event in final_presentation_agent.run_async(ctx):
                yield event
        else:
            # Handle chitchat
            async for event in chitchat_agent.run_async(ctx):
                yield event


root_agent = EvidencingCoordinator(name="EvidencingCoordinator")
