#!/bin/sh
# Start the Voice Lock app on macOS / Linux:  sh run.sh
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
    echo "The app is not set up yet. Run:  sh setup.sh"
    exit 1
fi
exec .venv/bin/python run.py
