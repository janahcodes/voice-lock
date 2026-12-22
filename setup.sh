#!/bin/sh
# One-time setup for macOS / Linux:  sh setup.sh
cd "$(dirname "$0")" || exit 1
for candidate in python3.11 python3.12 python3.13 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
        exec "$candidate" scripts/bootstrap.py "$@"
    fi
done
echo "Python 3.10 or newer was not found. Install it from python.org and run this again."
exit 1
