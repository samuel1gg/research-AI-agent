#!/usr/bin/env python3
"""Run the FastAPI server. Usage: python scripts/run_api.py [--port 8000]."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import get_settings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default=None, help="Host (default from env API_HOST)")
    parser.add_argument("--port", type=int, default=None, help="Port (default from env API_PORT)")
    args = parser.parse_args()
    settings = get_settings()
    host = args.host or settings.api_host
    port = args.port or settings.api_port
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=host,
        port=port,
        reload=True,
    )


if __name__ == "__main__":
    main()
