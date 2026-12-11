"""Bounded local MCP connection check using the SDK, not import success."""
import asyncio
import sys
async def probe():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    params=StdioServerParameters(command=sys.executable,args=["-m","anlamatlasi.mcp_server"])
    async with stdio_client(params) as (read,write):
        async with ClientSession(read,write) as session:
            await session.initialize()
            tools=await session.list_tools()
            return [t.name for t in tools.tools]
def check_connection():
    async def bounded():
        return await asyncio.wait_for(probe(),timeout=20)
    return asyncio.run(bounded())
