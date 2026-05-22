# import basics
import os
from dotenv import load_dotenv

# import streamlit
import streamlit as st

# import langchain
from langchain.agents import AgentExecutor, create_react_agent
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool

# load environment variables
load_dotenv()  

###############################   INITIALIZE EMBEDDINGS MODEL  #################################################################################################

embeddings = OllamaEmbeddings(
    model=os.getenv("EMBEDDING_MODEL"),
)

###############################   INITIALIZE CHROMA VECTOR STORE   #############################################################################################

vector_store = Chroma(
    collection_name=os.getenv("COLLECTION_NAME"),
    embedding_function=embeddings,
    persist_directory=os.getenv("DATABASE_LOCATION"), 
)

###############################   INITIALIZE CHAT MODEL   #######################################################################################################

llm = init_chat_model(
    os.getenv("CHAT_MODEL"),
    model_provider=os.getenv("MODEL_PROVIDER"),
    temperature=0
)

# Creating a flexible tool that accepts any variable shape to prevent Pydantic crashes
@tool
def retrieve(query: any) -> str:
    """Retrieve information related to a search query text keyword from the internal vector store."""
    
    clean_query = ""
    
    # If the model stubbornly passes a raw dictionary structure instead of a string
    if isinstance(query, dict):
        # Look for typical keys the LLM or Pydantic might have injected
        if "query" in query:
            clean_query = str(query["query"])
        elif "input" in query:
            clean_query = str(query["input"])
        else:
            # Fallback: extract the very first string value it finds in the dictionary values
            strings = [str(v) for v in query.values() if isinstance(v, str) and "string" not in v.lower()]
            clean_query = strings[0] if strings else str(list(query.values())[0])
    else:
        clean_query = str(query)
        
    # Extra safety guard for cleaning up lingering template fragments
    clean_query = clean_query.replace("{'type': 'string'}", "").strip()
    
    # Perform standard vector similarity lookup
    retrieved_docs = vector_store.similarity_search(clean_query, k=2)

    serialized = ""
    for doc in retrieved_docs:
        source = doc.metadata.get('source', 'Unknown source')
        serialized += f"Source: {source}\nContent: {doc.page_content}\n\n"

    return serialized

# combine tools
tools = [retrieve]

# ReAct prompt layout to enforce precise structural execution blocks
react_prompt = PromptTemplate.from_template("""You are a helpful assistant. You have access to the following tools:

{tools}

To use a tool, please use the following exact format:

Thought: Do I need to look something up? Yes.
Action: the action to take, should be one of [{tool_names}]
Action Input: a simple plain text string keywords search phrase
Observation: the result of the action

... (this Thought/Action/Action Input/Observation can repeat N times)

Thought: I now know the final answer.
Final Answer: The final response to the user. Always cite the exact Source path found in your observation context.

Chat History:
{chat_history}

Question: {input}
Thought: {agent_scratchpad}""")

# build agent
agent = create_react_agent(llm, tools, react_prompt)

# build executor with robust safety limits for local computation speeds
# Build executor with expanded safety limits for local CPU processing speeds
agent_executor = AgentExecutor(
    agent=agent, 
    tools=tools, 
    verbose=True,
    handle_parsing_errors=True,  # Automatically catches and formats broken LLM strings
    max_iterations=6,            # Increased from 3 to 6 to give the model more turns
    max_execution_time=90.0      # Gives the model up to 90 seconds to respond before cutting off
)

# initiating streamlit app
st.set_page_config(page_title="Agentic RAG Chatbot", page_icon="🦜")
st.title("🦜 Agentic RAG Chatbot")

# initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# display chat messages from history on app rerun
for message in st.session_state.messages:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(message.content)
    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(message.content)

# create the bar where we can type messages
user_question = st.chat_input("How are you?")

# did the user submit a prompt?
if user_question:

    # add the message from the user (prompt) to the screen with streamlit
    with st.chat_message("user"):
        st.markdown(user_question)

    st.session_state.messages.append(HumanMessage(content=user_question))

    # invoking the agent
    result = agent_executor.invoke({"input": user_question, "chat_history": st.session_state.messages})

    ai_message = result["output"]

    # adding the response from the llm to the screen (and chat)
    with st.chat_message("assistant"):
        st.markdown(ai_message)

    st.session_state.messages.append(AIMessage(content=ai_message))