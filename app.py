import streamlit as st
from langchain_groq import ChatGroq

from langchain_community.utilities import ArxivAPIWrapper,WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun,WikipediaQueryRun,DuckDuckGoSearchRun
from langchain.agents import initialize_agent,AgentType
from langchain.callbacks import StreamlitCallbackHandler
from langchain.agents.agent import AgentOutputParser
from langchain.schema import AgentAction, AgentFinish
from typing import Union

import os
from dotenv import load_dotenv
load_dotenv()
os.environ['Langchain_api_key']=os.getenv('LANGCHAIN_API_KEY')

## Arxiv and wikipedia Tools
arxiv_wrapper=ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=200)
arxiv=ArxivQueryRun(api_wrapper=arxiv_wrapper)

api_wrapper=WikipediaAPIWrapper(top_k_results=1,doc_content_chars_max=200)
wiki=WikipediaQueryRun(api_wrapper=api_wrapper)

search=DuckDuckGoSearchRun(name="Search")



class CustomOutputParser(AgentOutputParser):
    def parse(self, text: str) -> Union[AgentAction, AgentFinish]:
        try:
            # Attempt to parse the output as usual
            return super().parse(text)
        except ValueError:
            # Handle cases where both a final answer and an invalid action are present
            if "Final Answer:" in text:
                final_answer = text.split("Final Answer:")[-1].strip()
                return AgentFinish(return_values={"output": final_answer}, log=text)
            elif "Thought:" in text:
               # If the output contains a thought but no valid action, return an error message
               return AgentFinish(
                   return_values={"output": "I'm sorry, I couldn't process your request. Please try again."},
                   log=text,
                )
            raise ValueError(f"Failed to parse output: {text}")

st.title("🔎 LangChain - Chat with search")

## Sidebar for settings
st.sidebar.title("Settings")
api_key=st.sidebar.text_input("Enter your Groq API Key:",type="password")

if "messages" not in st.session_state:
    st.session_state["messages"]=[
        {"role":"assisstant","content":"Hi,I'm a chatbot who can search the web. How can I help you?"}
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg['content'])

if prompt:=st.chat_input(placeholder="What is machine learning?"):
    st.session_state.messages.append({"role":"user","content":prompt})
    st.chat_message("user").write(prompt)

    llm=ChatGroq(groq_api_key=api_key,model_name="Llama3-8b-8192",streaming=True)
    tools=[search,arxiv,wiki]

    search_agent=initialize_agent(tools,llm,agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,handling_parsing_errors=True,output_parser=CustomOutputParser())

    with st.chat_message("assistant"):
        try:
            st_cb=StreamlitCallbackHandler(st.container(),expand_new_thoughts=False)
            response=search_agent.run(st.session_state.messages,callbacks=[st_cb])
            st.session_state.messages.append({'role':'assistant',"content":response})
            st.write(response)
        except ValueError as e:
            st.error(f"Error: {e}")
            st.session_state.messages.append({'role':'assistant',"content":f"Error: {e}"})
