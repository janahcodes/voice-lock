"""Start the lock screen and open it in the browser.

    python run.py

The microphone only works on http://localhost (browsers block it on other
plain-http addresses), so always open the page on the computer running this.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def is_listening(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def free_port(first: int = 8501, tries: int = 20) -> int:
    for port in range(first, first + tries):
        if not is_listening(port):
            return port
    raise SystemExit("No free port found between 8501 and 8520.")


def main() -> int:
    port = int(os.environ.get("VOICELOCK_PORT") or free_port())
    command = [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
               "--server.port", str(port), "--server.headless", "true",
               "--server.address", "localhost", "--browser.gatherUsageStats", "false"]
    server = subprocess.Popen(command, cwd=str(ROOT))
    url = f"http://localhost:{port}"
    try:
        deadline = time.time() + 90
        while time.time() < deadline and server.poll() is None and not is_listening(port):
            time.sleep(0.5)
        if server.poll() is not None:
            print("The app stopped while starting. Scroll up for the error message.")
            return server.returncode or 1
        print(f"\nVoice Lock is running at {url}  (press Ctrl+C here to stop)\n")
        if not os.environ.get("VOICELOCK_NO_BROWSER"):
            webbrowser.open(url)
        return server.wait()
    except KeyboardInterrupt:
        return 0
    finally:
        if server.poll() is None:
            server.terminate()


if __name__ == "__main__":
    sys.exit(main())
