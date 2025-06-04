#!/bin/bash

if command -v uv >/dev/null 2>&1
then
    echo "uv will be used to create project"
    uv venv
    source .venv/bin/activate
    uv pip install -r pyproject.toml
else
    echo "uv not found, using ordinary venv"
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
fi

./run_vtab.sh
