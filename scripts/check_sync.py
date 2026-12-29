import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from fastapi.testclient import TestClient

from main import create_app
from services.robot_connection import PROTOCOL_VERSION, RobotConnection
from services.task_manager import TaskError, TaskManager, load_products


class ConnectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.records = Path(tmp.name) / "orders.jsonl"
        products = load_products(Path(__file__).resolve().parents[1] / "products.json")
        self.tasks = TaskManager(products, dict.fromkeys(products, "shelf_1"), self.records)
        self.link = RobotConnection(self.tasks, 3.0)
        self.packet = {"worker_id": "mock-robot", "protocol_version": PROTOCOL_VERSION,
                       "navigation_mode": "mock", "simulation": True, "available": True,
                       "detail": "可接单", "task": None}
        self.link.sync(self.packet)

    def test_lan_uses_socket_source_without_robot_token(self):
        config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.lan.yaml").read_text(encoding="utf-8"))
        with patch.dict(os.environ, {"RETAIL_ROBOT_TOKEN": "old-value"}):
            app = create_app(config)
        address = config["robot_allowed_ip"]

        async def from_peer(scope, receive, send):
            await app(dict(scope, client=(address, 50000)), receive, send)

        client = TestClient(from_peer)
        path = "/api/robot/sync"
        self.assertEqual(client.post(path, json=self.packet).status_code, 200)
        address = "192.168.50.51"
        headers = {"X-Forwarded-For": config["robot_allowed_ip"]}
        self.assertEqual(client.post(path, headers=headers, json=self.packet).status_code, 403)
        self.assertEqual(client.get("/admin").status_code, 401)
        self.assertEqual(client.get("/api/admin/status").status_code, 401)
        with self.assertRaises(ValueError):
            create_app(dict(config, robot_allowed_ip=None))

    def test_wifi_outage_and_late_unclaimed_order(self):
        self.tasks.create("chips_blue", "蓝色薯片", self.link.ready_robot())
        self.link.last_seen -= 10
        self.tasks.task["started_clock"] -= 10
        state = self.link.status(admin=True)
        self.assertTrue(state["reconnecting"])
        self.assertFalse(state["connected"] or state["available"])
        self.assertIsNone(self.link.sync(self.packet)["assignment"])
        self.assertEqual(self.link.status()["task"]["phase"], "FAILED")
        self.assertTrue(self.link.status()["available"])
        self.assertFalse(json.loads(self.records.read_text(encoding="utf-8"))["success"])

    def test_replayed_result_after_lost_ack_is_recorded_once(self):
        order = self.tasks.create("chips_blue", "蓝色薯片", self.link.ready_robot())
        assignment = self.link.sync(self.packet)["assignment"]
        result = {"task_id": order["task_id"], "phase": "DONE", "arm": assignment["arm"],
                  "prompt_sent": assignment["prompt"], "step": 5, "message": "完成", "sequence": 5}
        packet = dict(self.packet, available=False, task=result)
        self.link.sync(packet)
        self.link.last_seen -= 10
        self.assertEqual(self.link.sync(packet)["terminal_ack"], order["task_id"])
        self.assertEqual(len(self.records.read_text(encoding="utf-8").splitlines()), 1)
        self.assertIsNone(self.link.sync(self.packet)["assignment"])
        self.assertTrue(self.link.status()["available"])

    def test_outage_blocks_new_orders_and_old_camera_frames(self):
        self.link.previews["head"] = b"stale"
        self.link.last_seen -= 1.2
        self.assertIsNone(self.link.camera("head"))
        with self.assertRaises(TaskError):
            self.tasks.create("chips_blue", "蓝色薯片", self.link.ready_robot())
        self.link.last_seen -= 15
        self.assertFalse(self.link.status()["reconnecting"])
        self.link.sync(self.packet)
        self.assertIsNone(self.link.camera("head"))

    def test_fixed_inference_requires_the_current_admin_gate(self):
        fixed = dict(self.packet, navigation_mode="fixed", simulation=False)
        self.link.sync(fixed)
        with self.assertRaises(TaskError):
            self.tasks.create("chips_blue", "蓝色薯片", self.link.ready_robot())
        order = self.tasks.create("chips_blue", "蓝色薯片", self.link.ready_robot(), checkpoint="bpxtest/first/49999")
        assignment = self.link.sync(fixed)["assignment"]
        self.assertEqual(assignment["station_id"], "fixed")
        wait = {"command": "confirm_inference", "gate_id": "current", "station_id": "fixed"}
        report = {"task_id": order["task_id"], "arm": assignment["arm"], "sequence": 1,
                  "phase": "WAITING_OPERATOR", "step": 0, "message": "wait", "wait": wait, "prompt_sent": None}
        self.link.sync(dict(fixed, task=report))
        with self.assertRaises(TaskError):
            self.link.control(order["task_id"], "confirm_inference", "old", "fixed")
        report.update(phase="VLA_INFERENCE", sequence=2, wait=None)
        with self.assertRaises(TaskError):
            self.link.sync(dict(fixed, task=report))
        command = self.link.control(order["task_id"], "confirm_inference", "current", "fixed")
        report["ack_controls"] = [command["command_id"]]
        self.link.sync(dict(fixed, task=report))
        report.update(phase="DONE", sequence=3, prompt_sent=assignment["prompt"], action_shape=[30, 23])
        self.assertEqual(self.link.sync(dict(fixed, task=report))["terminal_ack"], order["task_id"])
        record = json.loads(self.records.read_text(encoding="utf-8"))
        self.assertEqual((record["run_type"], record["action_shape"]), ("real_inference", [30, 23]))
