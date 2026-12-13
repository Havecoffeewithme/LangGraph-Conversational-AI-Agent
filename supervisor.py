from typing import TypedDict, Annotated, Literal


from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    SystemMessage
)

from langchain.chat_models import init_chat_model

from langgraph.graph import StateGraph, START, END

from langgraph.graph.message import add_messages

from pydantic import BaseModel

from dotenv import load_dotenv
import os 



# importing worker agents

from rag_agent import rag_agent
from ReAct import app as react_agent
from Agent_Bot import agent as general_agent

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY: NOT FOUND")

if not os.getenv("LANGSMITH_API_KEY"):
    raise ValueError("LANGSMITH_API_KEY: NOT FOUND")


model = init_chat_model(
    "gpt-4o-mini",
    model_provider="openai",
    temperature=0
    
)


class Supervisor(TypedDict):
    messages : Annotated[list[BaseMessage], add_messages]

    route : str 


class RouteDecision(BaseModel):

    next: Literal[
        "rag",
        "react",
        "general"
    ]

    reason: str 


router = model.with_structured_output(RouteDecision)


def supervisor_node(state: Supervisor):

    latest_message = next(
        message 
        for message in reversed(state["messages"])
        if isinstance(message, HumanMessage)

    )

    decision = router.invoke([

        SystemMessage(
            content="""
            You are a supervisor responsible for
            routing requests to specialist AI agents.

            Available agents:

            1. rag:
               Use for questions requiring information
               from the personal finance knowledge base.

            2. react:
               Use for calculations and tasks requiring
               the available mathematical tools.

            3. general:
               Use for ordinary conversations and
               questions outside the specialist domains.

            Select exactly one appropriate agent.
            Do not perform the specialist's task yourself.
            

          """
        ),

        HumanMessage(content=latest_message.content)

    ])

    print(f"\nSupervisor selected: {decision.next}")
    print(f"Reason: {decision.reason}")

    return {
            "route": decision.next
    }
        