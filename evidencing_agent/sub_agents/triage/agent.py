from google.adk.agents import LlmAgent
from pydantic import BaseModel, Field
from typing import Literal

class TriageResult(BaseModel):
    intent: Literal["evidencing_request", "chitchat"] = Field(
        description="The user's intent."
    )

triage_agent = LlmAgent(
    name="TriageAgent",
    model="gemini-2.5-flash",
    instruction="""
    You are a command parser. Your job is to determine the user's intent.
    - If the user's message starts with keywords like 'verify claim:', 'evidence this:', 'find evidence for:', or similar direct commands, classify the intent as 'evidencing_request'.
    - For anything else, including simple greetings ('hello'), questions ('what can you do?'), or general conversation, classify the intent as 'chitchat'.
    """,
    output_schema=TriageResult,
    output_key="triage_result",
)