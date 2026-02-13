#!/usr/bin/env python3
"""Run the MCP server that exposes document/RAG tools over HTTP.
Usage: python scripts/run_mcp_server.py [--port 8001]
Or: python -m mcp_server.server
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MCP server (document/RAG tools) over HTTP")
    parser.add_argument("--port", type=int, default=8001, help="Port for MCP server")
    parser.add_argument("--stdio", action="store_true", help="Use stdio transport instead of HTTP")
    args = parser.parse_args()
    from mcp_server.server import mcp
    if args.stdio:
        mcp.run()
    else:
        mcp.run(transport="http", host="0.0.0.0", port=args.port)
