"""
Restart the backend on port 8000. Run from the project root:
    .venv/bin/python3 restart_server.py
"""
import subprocess, sys, time, os

print("Killing old server on port 8000...")
subprocess.run("fuser -k 8000/tcp 2>/dev/null || true", shell=True)
time.sleep(2)

print("Starting fresh uvicorn on port 8000...")
proc = subprocess.Popen(
    [
        sys.executable,
        "-m", "uvicorn",
        "backend.app.main:app",
        "--host", "0.0.0.0",
        "--port", "8000",
    ],
    cwd=os.path.dirname(os.path.abspath(__file__)),
)

print(f"Server started (PID {proc.pid}). Press Ctrl+C to stop.")
try:
    proc.wait()
except KeyboardInterrupt:
    proc.terminate()
    print("Server stopped.")
