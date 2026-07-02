import asyncio

from langchain.agents import create_agent
from config import CONFIG
from mcp_service.mcp_client import McpClientManager


async def main():
    """独立测试 MCP 定位/天气工具是否可用，不走完整 RAG 知识库流程。"""

    # 自动获取公网 IP（优先用配置的，否则自动检测）。
    ip = CONFIG.ip or await CONFIG.get_public_ip()
    print(f"[使用IP] {ip}")
    if not ip:
        print("⚠ 无法获取公网 IP，请在 config.py 中手动设置 `ip` 字段")
        return

    manager = McpClientManager()
    # 只加载定位和天气工具，用来验证 MCP Server 与 API Key 配置是否正常。
    get_location = await manager.get_tools_for("location")
    get_weather = await manager.get_tools_for("weather")
    agent = create_agent(
        model=CONFIG.create_llm(),
        tools=[*get_location, *get_weather],
        system_prompt="你是一个天气查询助手，根据用户IP地址，告诉目前用户所在位置及当天天气信息。不说废话"
)
    # 这里把 IP 当成用户输入，让 Agent 自己决定调用定位/天气工具。
    result = await agent.ainvoke(
        {
            "messages": [{"role": "user", "content": ip}]
        }
    )
    print(result["messages"][-1].content)

if __name__ == '__main__':
    asyncio.run(main())
