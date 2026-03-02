from typing import Annotated

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages
from langgraph.managed import IsLastStep
from pydantic import BaseModel, Field


class AgentState(BaseModel):
    messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)
    observation: str = ""
    reflection: str = ""
    knowledge: str = ""
    moves: int = 0
    score: int = 0
    reward: int = 0
    gameplay_steps: int = 0
    iteration_count: int = 0
    has_won: bool = False
    has_lost: bool = False
    is_last_step: IsLastStep = False
