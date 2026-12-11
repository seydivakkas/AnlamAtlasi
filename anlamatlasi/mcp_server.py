"""Local stdio MCP tools; no network listener or arbitrary file access."""
from mcp.server.fastmcp import FastMCP
from .similarity import pair_score,vector_statistics as stats

server=FastMCP("AnlamAtlasi")

@server.tool()
def compare_vectors(a:list[float],b:list[float])->float:
    """Cosine similarity of two normalized 2048-dimensional vectors."""
    return pair_score([a,b])

@server.tool()
def vector_statistics(vector:list[float])->dict:
    """Statistics of a normalized 2048-dimensional vector."""
    return stats(vector)

if __name__=="__main__":
    server.run(transport="stdio")
