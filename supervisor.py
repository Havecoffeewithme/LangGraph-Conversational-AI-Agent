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


class SupervisorState(TypedDict):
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


def supervisor_node(state: SupervisorState):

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



"""
creating the worker adapter 
It standardises how the supervisor communicates with different agents 

"""

def make_worker_node(worker_graph):

    def worker_node(state: SupervisorState):

        latest_message = next (
            message 
            for message in reversed(state["messages"])
            if isinstance(message, HumanMessage)
        )

        # invokes the selected specialist 
        # we are invoking another compiled LangGraph application from inside a node of our main graph
        result = worker_graph.invoke({
            "messages": [latest_message]
        })

        # Extract the specialist's final response
        answer = next(
            (
            message 
            for message in reversed(result["messages"])
            if isinstance(message, AIMessage)
            and message.content
        ), 
        None 
        )
        if answer is None: 
            raise RuntimeError(
                "Specialist did not return an AI response."
            )

        print("\nSpecialist completed the task")


        # return the answer to the supervisor's state 
        return {
            "messages": [
                AIMessage(content=answer.content)
            ]
        }

    return worker_node


# creating the graph 
builder = StateGraph(SupervisorState)

# Register the supervisor 
builder.add_node(
    "supervisor",
    supervisor_node
)

# Register the specialist agents 
builder.add_node(
    "rag",
    make_worker_node(rag_agent)
)

builder.add_node(
    "react",
    make_worker_node(react_agent)
)

builder.add_node(
    "general",
    make_worker_node(general_agent)
)


# Starts the supervisor 
builder.add_edge(
    START,
    "supervisor"
)

# Conditional routing 
builder.add_conditional_edges(
    "supervisor",
    lambda state: state["route"],

    {
        "rag": "rag",
        "react": "react",
        "general": "general"

    }

)


# Every specialist return to the end 

builder.add_edge("rag", END)
builder.add_edge("react", END)
builder.add_edge("general", END)


# compiles the application 
supervisor_agent = builder.compile()



if __name__ == "__main__":
    print("\n===============MULTI AGENT SUPERVISOR==============")

    while True:
        user_input = input("\nYou: ")

        if user_input.lower() in ["exit", "quit"]:
            break 

        result = supervisor_agent.invoke({
            "messages": [
                HumanMessage(content=user_input)
            ]
        })

        print("\n================= FINAL RESPONSE =================")


        print(result["messages"][-1].cotent)



# uv run python supervisor.py and fix the drafter 













