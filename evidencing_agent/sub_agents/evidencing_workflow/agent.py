import os
from typing import AsyncGenerator

from google.adk.agents import Agent, SequentialAgent, BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
# REMOVED: google_search is no longer needed
# REMOVED: ParallelAgent is no longer needed
from google.adk.tools import FunctionTool
from google.adk.tools.tool_context import ToolContext
from pydantic import BaseModel, Field

# --- Custom Tool (Unchanged) ---
async def search_document_library(query: str, tool_context: ToolContext) -> dict:
    from pathlib import Path
    project_root = Path(__file__).parent.parent.parent.parent
    artifacts_path = project_root / "artifacts"
    found_snippets, sources = [], []
    try:
        if not os.path.isdir(artifacts_path): return {"error": f"Artifacts directory not found at {artifacts_path}"}
        for filename in os.listdir(artifacts_path):
            if filename.endswith(".txt"):
                filepath = os.path.join(artifacts_path, filename)
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()
                    if any(word.lower() in content.lower() for word in query.lower().split()):
                        snippet = content[:300] + "..." if len(content) > 300 else content
                        found_snippets.append(snippet)
                        sources.append(filename)
        if not found_snippets: return {"status": "success", "message": "No relevant documents found."}
        return {"status": "success", "snippets": found_snippets, "sources": sources}
    except Exception as e: return {"status": "error", "message": str(e)}

# --- Pydantic Schemas (Unchanged) ---
class ClaimAnalysisResult(BaseModel):
    claim_to_verify: str = Field(description="A concise summary of the core claim.")
    search_queries: list[str] = Field(description="A list of 2-3 precise search strings for the document library.")

class AuditResult(BaseModel):
    is_supported: bool = Field(description="Does the text support the claim based on the evidence?")
    reasoning: str = Field(description="A brief analysis summarizing the key evidence found.")

# --- Specialist Agents (Simplified) ---
setup_agent = Agent(name="SetupAgent", model="gemini-2.5-flash", instruction="From the user's full input, extract ONLY the factual claim. Respond with NOTHING but the extracted claim text.", output_key="user_claim")
claim_analysis_agent = Agent(name="claim_analysis_agent", model="gemini-2.5-flash", instruction="Based on the user's claim: '{user_claim}', generate a JSON with 'claim_to_verify' and 'search_queries'.", output_schema=ClaimAnalysisResult, output_key="claim_details")

class UnpackClaimDetailsAgent(BaseAgent):
    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        details = ctx.session.state.get("claim_details")
        unpacked_claim, queries = "", []
        if isinstance(details, dict): unpacked_claim, queries = details.get("claim_to_verify", ""), details.get("search_queries", [])
        elif isinstance(details, ClaimAnalysisResult): unpacked_claim, queries = details.claim_to_verify, details.search_queries
        yield Event(author=self.name, actions=EventActions(state_delta={"unpacked_claim": unpacked_claim, "unpacked_search_queries": queries}))

# MODIFIED: The document search agent is now the primary and only search agent.
document_search_agent = Agent(name="document_search_agent", model="gemini-2.5-flash", instruction="Search the local document library using the tool for these queries: {unpacked_search_queries}", tools=[search_document_library], output_key="document_evidence")

# MODIFIED: Prompt updated to only reference internal document evidence.
evidence_synthesis_agent = Agent(
    name="evidence_synthesis_agent",
    model="gemini-2.5-flash",
    instruction="You are a bid writer. Rewrite and expand on the claim: '{unpacked_claim}'. Use the provided evidence from the document library and cite your sources in-line (e.g., `[source: filename.txt]`).\n\nEvidence:\n{document_evidence}",
    output_key="synthesized_text"
)

# MODIFIED: Prompt updated to only reference internal document evidence.
auditing_agent = Agent(
    name="auditing_agent",
    model="gemini-2.5-flash",
    instruction="You are a fact-checker. Analyze if the 'synthesized_text' supports the 'original_claim' based on the 'evidence' from the document library.\nClaim: {unpacked_claim}\nText: {synthesized_text}\nEvidence: {document_evidence}",
    output_schema=AuditResult,
    output_key="final_audit_result"
)

class UnpackAuditResultAgent(BaseAgent):
    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        audit_result = ctx.session.state.get("final_audit_result")
        is_supported, reasoning = False, "Audit did not complete."
        if isinstance(audit_result, dict): is_supported, reasoning = audit_result.get("is_supported", False), audit_result.get("reasoning", "")
        elif isinstance(audit_result, AuditResult): is_supported, reasoning = audit_result.is_supported, audit_result.reasoning
        yield Event(author=self.name, actions=EventActions(state_delta={"audit_is_supported": is_supported, "audit_reasoning": reasoning}))

# --- The Main Workflow Agent (SIMPLIFIED) ---
evidencing_workflow_agent = SequentialAgent(
    name="EvidencingWorkflowAgent",
    sub_agents=[
        setup_agent,
        claim_analysis_agent,
        UnpackClaimDetailsAgent(name="UnpackClaimDetailsAgent"),
        document_search_agent, # MODIFIED: We now call the search agent directly.
        evidence_synthesis_agent,
        auditing_agent,
        UnpackAuditResultAgent(name="UnpackAuditResultAgent"),
    ],
)