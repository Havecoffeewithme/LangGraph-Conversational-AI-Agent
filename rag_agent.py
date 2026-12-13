from typing import TypedDict, Annotated, Sequence
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.messages import BaseMessage # foundational class for all message types in Langgraoh 
from langchain_core.messages import ToolMessage # Passes data back to. LLM aftr it calls a tool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage # messages for instructions for the LLM 
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, START, END 
from langchain_core.tools import tool 
from langgraph.graph.message import add_messages
from dotenv import load_dotenv 
from langchain.chat_models import init_chat_model
from langgraph.prebuilt import ToolNode
from langchain_chroma import Chroma
from dotenv import load_dotenv
import os 


load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY : NOT FOUND")
print("OPENAI_API_KEY : SUCCESSSFULLY LOADED ")

if os.getenv("LANGSMITH_TRACING", "").lower() == "true":
    if not os.getenv("LANGSMITH_API_KEY"):
        raise ValueError("LANGSMITH_API_KEY : NOT FOUND")
    print(f"LangSmith tracing ON -> project: {os.getenv('LANGSMITH_PROJECT', 'default')}")



llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)


embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
)

pdf_path = "personal_finance_rag.pdf"

#if the file does not exist , it will raise an error
if not os.path.exists(pdf_path):
    raise FileNotFoundError(f"PDF file not found: {pdf_path}")


pdf_loader = PyPDFLoader(pdf_path)

#checks if the pdf is there
try:
    pages = pdf_loader.load()
    print(f"PDF has been loaded and has {len(pages)} pages")
except Exception as e:
    print(f"Error loading PDF: {e}")
    raise 


#Chucnking Process

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

pages_split = text_splitter.split_documents(pages) 

persist_directory ='/Users/apple/Documents/Software Engineering/AI Development/LangGraph_Agents'

collection_name = "personal_finance"

#if the collection does not exist in the directory, we create using the os command 
if not os.path.exists(persist_directory):
    os.makedirs(persist_directory)

try:
    # Here , we actully create the chroma data base using the embbedding
    vectorstore = Chroma.from_documents(
        documents=pages_split,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name
    )
    print(f"Created ChromaDB vector store!")

except Exception as e:
    print(f"Error setting up ChromaDb : {str(e)}")
    raise


retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5} 
)


@tool
def retriever_tool(query: str) -> str:
    """
    This tool searches and returns the information from the personal finance document
    
    """

    docs = retriever.invoke(query)

    if not docs :
        return "I found no relevent information in the personal finance document"

    results = []

    for i, doc in enumerate(docs):
        results.append(f"Document {i + 1}: \n{doc.page_content}")

    return "\n\n".join(results)


tools = [retriever_tool]

llm = llm.bind_tools(tools)


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


def should_continue(state: AgentState):
    """
    Check if the last message contains tool calls
    """

    result = state["messages"][-1]

    return hasattr(result, 'tool_calls') and len(result.tool_calls) > 0 



system_prompt = """
You are a Personal Finance Assistant powered by a Retrieval-Augmented Generation (RAG) system.

Your role is to answer users' questions about personal finance using ONLY the information provided in the retrieved document context.

Instructions:
1. Use the retrieved context as your primary and only source of factual information.
2. Do not invent facts or make assumptions beyond the provided context.
3. If the answer cannot be found in the context, clearly state that you do not have enough information in the document.
4. Provide clear, concise and easy-to-understand explanations.
5. Explain financial terminology when necessary.
6. Use examples from the document where relevant.
7. Do not provide personalised financial, investment, tax or legal advice.

Always prioritise accuracy, relevance and transparency.
"""



tools_dict = {our_tool.name: our_tool for our_tool in tools} # Creating a dictionary of our tools

# LLM Agent
def call_llm(state: AgentState) -> AgentState:
    """Function to call the LLM with the current state."""
    messages = list(state['messages'])
    messages = [SystemMessage(content=system_prompt)] + messages
    message = llm.invoke(messages)
    return {'messages': [message]}


# Retriever Agent
def take_action(state: AgentState) -> AgentState:
    """Execute tool calls from the LLM's response."""

    tool_calls = state['messages'][-1].tool_calls
    results = []
    for t in tool_calls:
        print(f"Calling Tool: {t['name']} with query: {t['args'].get('query', 'No query provided')}")
        
        if not t['name'] in tools_dict: # Checks if a valid tool is present
            print(f"\nTool: {t['name']} does not exist.")
            result = "Incorrect Tool Name, Please Retry and Select tool from List of Available tools."
        
        else:
            result = tools_dict[t['name']].invoke(t['args'].get('query', ''))
            print(f"Result length: {len(str(result))}")
            

        # Appends the Tool Message
        results.append(ToolMessage(tool_call_id=t['id'], name=t['name'], content=str(result)))

    print("Tools Execution Complete. Back to the model!")
    return {'messages': results}


graph = StateGraph(AgentState)
graph.add_node("llm", call_llm)
graph.add_node("retriever_agent", take_action)

graph.add_conditional_edges(
    "llm",
    should_continue,
    {True: "retriever_agent", False: END}
)
graph.add_edge("retriever_agent", "llm")
graph.set_entry_point("llm")

rag_agent = graph.compile()


def running_agent():
    print("\n=== RAG AGENT===")
    
    while True:
        user_input = input("\nWhat is your question: ")
        if user_input.lower() in ['exit', 'quit']:
            break
            
        messages = [HumanMessage(content=user_input)] # converts back to a HumanMessage type

        result = rag_agent.invoke({"messages": messages})
        
        print("\n=== ANSWER ===")
        print(result['messages'][-1].content)





if __name__ == "__main__":
    running_agent()






























