import os
import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from main import ROOT, create_app
from services.openpi import PolicyService
from services.task_manager import TaskError


FIRST = "pi05_bpx_cf_ours/bpx_quad_diff_fm_bs4_v004/49999"
SECOND = "pi05_bpx_next/retail_left_right/30000"
BROKEN = "pi05_bpx_next/broken/40000"
ADMIN = {"X-Retail-Admin": "1"}

# Python stands in for uv here. Its "run" script checks the launch contract and
# simulates the policy server health endpoint without loading any robot code.
FAKE_RUN = """
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

assert os.environ["CUDA_VISIBLE_DEVICES"] == "2,3"
assert os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.5"
assert sys.argv[1] == "scripts/serve_policy.py"
assert sys.argv[3] == "policy:checkpoint"
config = sys.argv[4].split("=", 1)[1]
path = Path(sys.argv[5].split("=", 1)[1])
assert path.is_absolute() and path.parent.parent.name == config
if path.parent.name == "broken":
    raise SystemExit(7)
class Health(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/healthz" else 404)
        self.end_headers()
        self.wfile.write(b"OK\\n")
HTTPServer(("127.0.0.1", int(sys.argv[2].split("=")[1])), Health).serve_forever()
"""


class PolicyTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.project = self.root / "project"
        (self.project / "scripts").mkdir(parents=True)
        (self.project / "scripts/serve_policy.py").touch()
        (self.project / "run").write_text(FAKE_RUN, encoding="utf-8")
        self.models = self.root / "models"
        for key in (FIRST, SECOND, BROKEN):
            for subdir in ("params", "assets"):
                (self.models / key / subdir).mkdir(parents=True)
        self.config = yaml.safe_load((ROOT / "config.lan.yaml").read_text(encoding="utf-8"))
        self.config.update(admin_password="testing", records_file=str(self.root / "records/orders.jsonl"),
                           robot_allowed_ip=None, robot_auth="token", robot_token="test-robot")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.settings = self.config["openpi"]
        self.assertEqual(self.settings["port"], 23789)
        self.settings.update(port=self.port, checkpoints_dir=str(self.models), project_dir=str(self.project),
                             uv=sys.executable, startup_timeout_seconds=15)

    def test_scan_and_validate_checkpoint(self):
        service = PolicyService(self.settings, self.root / "records")
        (self.models / "pi05_bpx_next/partial/50/params").mkdir(parents=True)
        self.assertCountEqual(service.choices()["checkpoints"], [FIRST, SECOND, BROKEN])
        self.assertEqual(service.choices()["preferred"], FIRST)
        for key in ("../outside/400", "/abs/path/1", "invalid", "pi05_bpx_next/partial/50"):
            with self.assertRaises(TaskError):
                service.command(key)
        self.assertEqual(service.command(FIRST)[4:], ["policy:checkpoint", "--policy.config=pi05_bpx_cf_ours",
                         f"--policy.dir={self.models / FIRST}"])

    def test_external_listener_cannot_be_stopped_or_replaced(self):
        service = PolicyService(self.settings, self.root / "records")
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", self.port))
            listener.listen()
            service._refresh()
            self.assertEqual(service.status()["phase"], "occupied")
            for key in (FIRST, None):
                with self.assertRaises(TaskError):
                    service.request(key)

    def test_log_preserves_handshake_and_errors_after_repeated_health_checks(self):
        records = self.root / "records"
        records.mkdir()
        opened = "INFO:openpi.serving.websocket_policy_server:Connection from IPC opened"
        failed = "INFO:websockets.server:connection rejected (400 Bad Request)"
        health = "INFO:websockets.server:connection rejected (200 OK)\n"
        (records / "openpi.log").write_text(f"{opened}\n{failed}\n" + health * 240, encoding="utf-8")
        auth = ("admin", os.getenv("RETAIL_ADMIN_PASSWORD") or "testing")
        with TestClient(create_app(self.config)) as web:
            response = web.get("/api/admin/openpi/log", auth=auth)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["log"].splitlines(), [opened, failed])

    def test_admin_lifecycle_and_rollback(self):
        auth = ("admin", os.getenv("RETAIL_ADMIN_PASSWORD") or "testing")
        url = "/api/admin/openpi"
        with TestClient(create_app(self.config)) as web:
            def change(key):
                body = {"action": "load", "checkpoint": key} if key else {"action": "stop"}
                return web.post(url, json=body, auth=auth, headers=ADMIN)

            def wait(phase):
                end = time.monotonic() + 22
                while time.monotonic() < end:
                    state = web.get("/api/admin/status", auth=auth).json()["openpi"]
                    if state["phase"] == phase:
                        return state
                    time.sleep(0.1)
                self.fail((state, web.get(url + "/log", auth=auth).json()))

            self.assertEqual(web.get(url).status_code, 401)
            self.assertEqual(web.post(url, json={"action": "load", "checkpoint": FIRST}).status_code, 401)
            self.assertEqual(web.post(url, json={"action": "stop"}, auth=auth).status_code, 403)
            self.assertNotIn("openpi", web.get("/api/status").json())
            wait("stopped")
            self.assertEqual(change("../outside/10").status_code, 422)
            self.assertEqual(change(FIRST).status_code, 202)
            self.assertEqual(change(SECOND).status_code, 409)
            self.assertEqual(wait("ready")["current"], FIRST)
            self.assertEqual(change(SECOND).status_code, 202)
            self.assertEqual(wait("ready")["current"], SECOND)
            self.assertEqual(change(BROKEN).status_code, 202)
            state = wait("ready")
            self.assertEqual(state["current"], SECOND)
            self.assertIn("已恢复", state["error"])
            self.assertEqual(web.get(url, auth=auth).json()["preferred"], SECOND)
            self.assertEqual(change(None).status_code, 202)
            self.assertIsNone(wait("stopped")["current"])

            packet = {"protocol_version": 2, "worker_id": "test-robot", "simulation": True,
                      "available": True, "navigation_mode": "mock"}
            headers = {"X-Robot-Token": os.getenv("RETAIL_ROBOT_TOKEN") or "test-robot"}
            self.assertEqual(web.post("/api/robot/sync", json=packet, headers=headers).status_code, 200)
            self.assertEqual(web.post("/api/orders", json={"product_id": "chips_blue"}).status_code, 201)
            self.assertEqual(change(FIRST).status_code, 409)
