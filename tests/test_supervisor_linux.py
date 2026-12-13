"""Exercise the shipped Linux supervisor as a separate process, with a small HTTP engine."""
import contextlib
import http.server
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


class EngineHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"fixture": True, "pid": os.getpid()}).encode())

    def log_message(self, *args):
        pass


def serve_engine(port, marker):
    def on_term(signum, frame):
        if Path("ignore-term").exists():
            return
        Path(f"graceful-{os.getpid()}").touch()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, on_term)
    print(f"engine fixture {marker} in {Path.cwd()}", flush=True)
    with http.server.HTTPServer(("127.0.0.1", port), EngineHandler) as server:
        server.serve_forever()


def unused_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def request(port, route, control=False, body=None, content_type=None):
    headers = {"X-NInfer-Supervisor": "1"} if control else {}
    if content_type is not None:
        headers["Content-Type"] = content_type
    method = "POST" if (control or body is not None) else "GET"
    req = urllib.request.Request(f"http://127.0.0.1:{port}{route}", data=body, headers=headers,
                                 method=method)
    try:
        with urllib.request.urlopen(req, timeout=3) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def wait_state(port, condition):
    deadline = time.monotonic() + 13
    state = {}
    while time.monotonic() < deadline:
        try:
            state = json.loads(request(port, "/api/state")[1])
            if condition(state):
                return state
        except (OSError, ValueError):
            pass
        time.sleep(0.1)
    raise AssertionError(f"state timeout: {state.get('engine')}, health={state.get('health')}")


@contextlib.contextmanager
def running(argv, **kwargs):
    process = subprocess.Popen(argv, **kwargs)
    try:
        yield process
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise


def exercise(binary, html, folder, managed):
    port = unused_port()
    engine_port = unused_port()
    while engine_port == port:
        engine_port = unused_port()
    marker = "arguments with spaces & $HOME"
    args = [str(Path(__file__).resolve()), "--engine", str(engine_port), marker]
    engine = {"engine_host": "127.0.0.1", "engine_port": engine_port, "unmanaged": not managed}
    request_log = folder / "requests.jsonl"
    engine["request_log"] = str(request_log)
    if managed:
        engine.update(executable=sys.executable, args=args, workdir=str(folder))
    config = folder / "supervisor.json"
    config.write_text(json.dumps({"engine": engine, "supervisor": {
        "port": port, "monitor_only": not managed, "logs_dir": str(folder / "logs")}}))
    with running([binary, "--config", config]) as supervisor:
        state = wait_state(port, lambda s: (s.get("host_memory") or {}).get("total_bytes", 0) > 0)
        assert state["host_memory"]["available_bytes"] <= state["host_memory"]["total_bytes"]
        assert state["monitor_only"] == (not managed)
        assert request(port, "/") == (200, html)
        # Verify PR #87 playground routes are wired on Linux and PDF rasterization fails explicitly.
        pdf_status, pdf_body = request(
            port, "/api/ocr/pdf?page=1&max_edge=1540", control=True,
            body=b"%PDF-1.4\n", content_type="application/pdf")
        assert pdf_status == 501, (pdf_status, pdf_body)
        pdf_err = json.loads(pdf_body)["error"]
        assert pdf_err["type"] == "unsupported" and "Linux" in pdf_err["message"]
        emb_status, emb_body = request(
            port, "/api/embeddings", control=True,
            body=json.dumps({"input": ["query", "passage"]}).encode(),
            content_type="application/json")
        assert emb_status == 503, (emb_status, emb_body)
        with request_log.open("w") as log:
            for _ in range(2):
                print(json.dumps({"event": "request_done", "status": "ok"}), file=log)
        wait_state(port, lambda s: s["requests"]["done"] == 2)
        replacement = folder / "replacement.jsonl"
        replacement.write_text(json.dumps({"event": "request_done", "status": "ok"}) + "\n")
        replacement.replace(request_log)
        wait_state(port, lambda s: s["requests"]["done"] == 1)
        duplicate = subprocess.run([binary, "--config", config], capture_output=True, timeout=5)
        assert duplicate.returncode and b"already running" in duplicate.stderr

        other = folder / "second.json"
        other.write_bytes(config.read_bytes())
        collision = subprocess.run([binary, "--config", other], capture_output=True, timeout=5)
        assert collision.returncode and b"cannot bind dashboard" in collision.stderr

        if managed:
            started = wait_state(port, lambda s: s["health"]["status"] == 200 and marker in s["log_tail"])
            assert f"{marker} in {folder}" in started["log_tail"]
            first_pid = started["engine"]["pid"]
            assert request(port, "/api/restart", True)[0] < 300
            def restarted(s):
                pid = s["engine"]["pid"]
                return (pid not in (0, first_pid) and s["health"]["status"] == 200
                        and json.loads(s["health"]["body"])["pid"] == pid)
            wait_state(port, restarted)
            assert not Path(f"/proc/{first_pid}").exists()
            assert (folder / f"graceful-{first_pid}").is_file()
            # Cover escalation when an engine accepts SIGTERM but cannot finish.
            (folder / "ignore-term").touch()
            assert request(port, "/api/stop", True)[0] < 300
            wait_state(port, lambda s: s["engine"]["pid"] == 0 and s["health"]["status"] == 0)
            stopped = wait_state(port, lambda s: s["engine"]["last_exit_code"] == 128 + signal.SIGKILL)
            assert stopped["engine"]["pid"] == 0
            (folder / "ignore-term").unlink()
            assert request(port, "/api/start", True)[0] < 300
            new = wait_state(port, lambda s: s["engine"]["pid"] and s["health"]["status"] == 200)
            child_pid = new["engine"]["pid"]
        else:
            for action in ("start", "stop", "restart"):
                assert request(port, "/api/" + action, True)[0] == 409
            for _ in range(2):
                with running([sys.executable, *args], cwd=folder, stdout=subprocess.DEVNULL):
                    state = wait_state(port, lambda s: s["health"]["status"] == 200)
                    assert state["admin_vram"]["fixture"] and state["engine"]["pid"] == 0
                wait_state(port, lambda s: s["health"]["status"] == 0)
        supervisor.terminate()
        assert supervisor.wait(timeout=10) == 0
        if managed:
            assert not Path(f"/proc/{child_pid}").exists()
            assert (folder / f"graceful-{child_pid}").is_file()


if __name__ == "__main__":
    if sys.argv[1] == "--engine":
        serve_engine(int(sys.argv[2]), sys.argv[3])
    else:
        binary = Path(sys.argv[1]).resolve()
        html = Path(sys.argv[2]).read_bytes()
        for managed in (False, True):
            with tempfile.TemporaryDirectory(prefix="ninfer supervisor ") as folder:
                exercise(binary, html, Path(folder), managed)
        print("Linux supervisor monitor and managed lifecycle passed")
