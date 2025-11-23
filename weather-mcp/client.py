from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os
from typing import List, TypedDict, Annotated
from langchain_mcp_adapters.client import MultiServerMCPClient
import asyncio
from langgraph.graph import StateGraph, START
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

load_dotenv()

API_KEY = os.getenv("GOOGLE_GENAI_API_KEY")

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash",google_api_key=os.getenv("GOOGLE_API_KEY")
)

client = MultiServerMCPClient(
     {
  "mcpServers": {
    "weather": {
      "command": "uv",
      "args": [
        "--directory",
        "D:\\AI\\MCP\\mcp\\weather-mcp\\weather.py",
        "run",
        "weather.py"
      ]
    }
  }
}
)

class ChatState(TypedDict):
     messages: Annotated[list[BaseMessage], add_messages]

async def build_graph():
     tools = await client.get_tools()
     print("Tools:", tools)

     llm_with_tools = llm.bind_tools(tools)

     async def chat_node(state: ChatState):
          message = state["messages"]
          response = await llm_with_tools.ainvoke(message)
          return {"messages": message + [AIMessage(content=response)]}
     
     tool_node = ToolNode(tools)
     graph = StateGraph(ChatState)

     graph.add_node("chat_node", chat_node)
     graph.add_node("tools", tool_node)

     graph.add_edge(START, "chat_node")
     graph.add_conditional_edges("chat_node", tools_condition)

     graph.add_edge("tools", "chat_node")

     chatbot = graph.compile()

     return chatbot

async def main():
     chatbot = await build_graph()
     result = await chatbot.ainvoke({"messages": [HumanMessage(content="Get me the weather forecast for New York City, NY.") ]})
     print(result["messages"][-1].content)

if __name__ == "__main__":
     asyncio.run(main())
