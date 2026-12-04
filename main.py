from symtable import Class
from typing import List
from pydantic import BaseModel,Field


from dotenv import load_dotenv
load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

class Source(BaseModel):
    """Schema for the source used by the agent"""

    url: str = Field(..., description="The url of the source")


class AgentResponse(BaseModel):
    """Schema for the agent response with answer and sources"""

    answer: str = Field(description="The agent's answer to the query")
    sources: List[Source] = Field(
        default_factory=list, description="List of sources used to generate the answer"
    )
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",temperature=0)
#llm = ChatOllama(model="llama3.2:3b",num_gpu=0)
tools = [TavilySearch()]
agent = create_agent(model=llm,tools=tools,response_format=AgentResponse)





def main():
    print("Hello from langchain-course!")
    result = agent.invoke({"messages": [HumanMessage(content="search for 3 job postings for an ai engineer using langchain in the bay area on linkedin and list their details?")]})
    print(result)

if __name__ == "__main__":
    main()
