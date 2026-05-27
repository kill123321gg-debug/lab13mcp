# bmi_agent.py — 基于LangGraph的BMI查询助手
import asyncio
from typing import TypedDict, Sequence, Annotated
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_ollama import ChatOllama
import operator

# MCP服务器地址
MCP_URL = "http://127.0.0.1:8000/mcp"


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]


llm = None
tools = None


async def call_bmi_tool(weight: float, height: float):
    """直接调用MCP工具"""
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client
    
    async with streamablehttp_client(MCP_URL) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("calculate_bmi", {"weight": weight, "height": height})
            
            if hasattr(result, 'content'):
                for content in result.content:
                    if hasattr(content, 'text'):
                        return content.text
            return str(result)


def agent_node(state: AgentState):
    """Agent节点：调用模型，决定是否需要调用工具"""
    global llm, tools
    messages = list(state["messages"])
    llm_with_tools = llm.bind_tools(tools)
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


async def tools_node(state: AgentState):
    """Tools节点：执行工具调用"""
    messages = list(state["messages"])
    last_message = messages[-1]
    
    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        
        if tool_name == "calculate_bmi":
            result = await call_bmi_tool(
                tool_args.get("weight", 0),
                tool_args.get("height", 0)
            )
        
        messages.append(
            ToolMessage(content=str(result), tool_call_id=tool_call["id"])
        )
    
    return {"messages": messages}


def should_continue(state: AgentState) -> str:
    """条件边：判断是否需要继续调用工具"""
    messages = state["messages"]
    last_message = messages[-1]
    
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "continue"
    else:
        return "end"


async def get_tools():
    """获取MCP工具定义"""
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client
    
    async with streamablehttp_client(MCP_URL) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools_response = await session.list_tools()
            
            print(f"MCP服务器返回的工具: {tools_response}")
            
            tools = []
            for tool in tools_response.tools:
                print(f"工具名称: {tool.name}")
                tools.append({
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "weight": {"type": "number", "description": "体重，单位公斤"},
                            "height": {"type": "number", "description": "身高，单位米"}
                        },
                        "required": ["weight", "height"]
                    }
                })
            
            return tools


async def main():
    global llm, tools
    
    llm = ChatOllama(model="qwen3:0.6b", base_url="http://localhost:11434")
    
    print("正在加载MCP工具...")
    tools = await get_tools()
    print(f"已加载工具: {[t['name'] for t in tools]}")
    
    if not tools:
        print("警告: 没有加载到任何工具！")
    
    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tools_node)
    
    workflow.set_entry_point("agent")
    
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {"continue": "tools", "end": END}
    )
    
    workflow.add_edge("tools", "agent")
    
    graph = workflow.compile()
    
    print("\n" + "="*50)
    print("BMI查询助手已启动（输入 exit 退出）")
    print("示例: 我身高 1.70 米，体重 60 公斤，帮我算一下 BMI")
    print("="*50 + "\n")
    
    while True:
        try:
            user_input = input("请输入: ")
            if user_input.lower() in ("exit", "quit"):
                break
            
            initial_state = {"messages": [HumanMessage(content=user_input)]}
            result = await graph.ainvoke(initial_state)
            
            print("\n助手回复:")
            for msg in result["messages"]:
                if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
                    print(msg.content)
            print()
        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    asyncio.run(main())
