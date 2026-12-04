from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage # foundational class for all message types in Langgraoh 
from langchain_core.messages import ToolMessage # Passes data back to. LLM aftr it calls a tool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage # messages for instructions for the LLM 
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END 
from langchain_core.tools import tool 
from langgraph.graph.message import add_messages
from dotenv import load_dotenv 
from langchain.chat_models import init_chat_model
from langgraph.prebuilt import ToolNode
from dotenv import load_dotenv
import os 



load_dotenv()


api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY : not successfully loaded")
print("API successfully loaded ")


# The global variable to store document content 
document_content = ""


class AgentState(TypedDict):
    messages : Annotated[Sequence[BaseMessage], add_messages]


@tool
def update(content: str) -> str: 
    """Updates the document with the provided content"""
    global document_content
    document_content = content
    return f"Document has been updated successfully! The current content is : \n{document_content}"



@tool 
def save(filename: str) -> str: 
    """Save the current docuent to a text file and finish the process
    Args:
        filename: Name for the text file
    
    """
    global document_content

    if not filename.endswith('.txt'):
        filename = f"{filename}.txt"

    try: 
        with open(filename, 'w') as file:
            file.write(document_content)
        print(f"\n Document has been saved successfully to '{filename}'.")
        return f"Document has been saved successfully to '{filename}' "

    except Exception as e:
        return f"Error saving document: {str(e)}"

tools = [update, save]

model = ChatOpenAI(model="gpt-4o-mini").bind_tools(tools)


def our_agent(state: AgentState) -> AgentState:
    system_prompt = SystemMessage(content=f""" 
    You are a Drafter, helpful writing assistant. You are going to help a user update and modify documents.

    - if the user wants to update or modify content, use the 'update' tool with the complete updated content.
    - if the user wants to save and finish,  you need to 'save' tool.
    - Make sure to always show the current document state after modifications

    The current document content is: {document_content}

    """)
    if not state["messages"]:
        user_input = "I'm ready to help you update a document. What would you like to create? "
        user_message = HumanMessage(content=user_input)

    else:
        user_input = input("\nWhat would you like to do with the document ? ")
        print(f"\n USER: {user_input}")
        user_message = HumanMessage(content=user_input)

    all_messages = [system_prompt] + list(state["messages"]) + [user_message]

    response = model.invoke(all_messages)

    print(f"\n AI: {response.content}")
    if hasattr(response, "tool_calls") and response.tool_calls:
        print(f"USING TOOLS: {[tc['name'] for tc in response.tool_calls]}")

    return {"messages": list(state["messages"]) + [user_message, response]}





