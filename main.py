#!/usr/bin/env python
"""
Production MLOps Platform Entrypoint Script.
Executes platform CLI commands.
"""
from src.cli import run_cli

if __name__ == "__main__":
    run_cli()
