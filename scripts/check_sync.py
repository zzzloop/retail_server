import json
import os
import tempfile
import unittest
from base64 import b64encode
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

    def test_camera_upload_is_independent_of_heartbeat_and_admin_fetch_is_conditional(self):
        config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.lan.yaml").read_text(encoding="utf-8"))
        config.update(admin_password="preview-test", records_file=str(self.records))
        app = create_app(config)

        async def from_worker(scope, receive, send):
            await app(dict(scope, client=(config["robot_allowed_ip"], 50000)), receive, send)

        client = TestClient(from_worker)
        admin = (config["admin_user"], os.getenv("RETAIL_ADMIN_PASSWORD") or "preview-test")
        camera = "/api/admin/cameras/head"
        upload = "/api/robot/previews"
        first = b"\xff\xd8first\xff\xd9"
        second = b"\xff\xd8second\xff\xd9"
        packet = {"worker_id": self.packet["worker_id"], "previews": {"head": b64encode(first).decode()}}
        self.assertEqual(client.post(upload, json=packet).status_code, 409)
        self.assertEqual(client.post("/api/robot/sync", json=self.packet).status_code, 200)
        self.assertEqual(client.post(upload, json=dict(packet, worker_id="another-worker")).status_code, 409)
        self.assertEqual(client.post(upload, json=packet).status_code, 204)
        self.assertEqual(client.get(camera).status_code, 401)
        response = client.get(camera, auth=admin)
        self.assertEqual(response.content, first)
        headers = {"If-None-Match": response.headers["etag"]}
        self.assertEqual(client.get(camera, headers=headers, auth=admin).status_code, 304)
        packet["previews"]["head"] = b64encode(second).decode()
        self.assertEqual(client.post(upload, json=packet).status_code, 204)
        self.assertEqual(client.get(camera, headers=headers, auth=admin).content, second)
        self.assertEqual(client.post(upload, json=dict(packet, previews={})).status_code, 204)
        self.assertEqual(client.get(camera, auth=admin).status_code, 404)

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
        self.link.upload_previews(self.packet["worker_id"], {"head": b64encode(b"\xff\xd8first\xff\xd9").decode()})
        self.assertIsNotNone(self.link.camera("head"))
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

    def test_bpx_real_order_uses_selected_arm_and_requires_start_and_finish_confirmations(self):
        bench = dict(self.packet, navigation_mode="bpx_pick", simulation=False)
        self.link.sync(bench)
        with self.assertRaises(TaskError):
            self.tasks.create("chips_red", "台架", self.link.ready_robot(), checkpoint="other/checkpoint/40000")
        checkpoint = "pi05_bpx_full_low_mem/test_run/30000"
        order = self.tasks.create("chips_red", "台架", self.link.ready_robot(), arm="right", checkpoint=checkpoint)
        task_id = order["task_id"]
        assignment = self.link.sync(bench)["assignment"]
        self.assertEqual((assignment["arm"], assignment["checkpoint"]), ("right", checkpoint))
        start = {"command": "confirm_bpx_pick", "gate_id": "start", "station_id": "fixed"}
        finish = {"command": "confirm_pick", "gate_id": "finish", "station_id": "fixed"}
        report = {"task_id": task_id, "arm": "right", "prompt_sent": None, "sequence": 1,
                  "phase": "WAITING_OPERATOR", "step": 0, "message": "wait", "wait": start}
        self.link.sync(dict(bench, task=report))
        report.update(phase="BPX_START_POSE", sequence=2, wait=None)
        with self.assertRaises(TaskError):
            self.link.sync(dict(bench, task=report))
        first = self.link.control(task_id, "confirm_bpx_pick", "start", "fixed")
        report["ack_controls"] = [first["command_id"]]
        self.link.sync(dict(bench, task=report))
        report.update(phase="VLA_PICK", sequence=3, wait=finish, policy_commands=4, action_shape=[30, 23],
                      prompt_sent=assignment["prompt"])
        self.link.sync(dict(bench, task=report))
        report.update(phase="DONE", sequence=4, wait=None, hold_sent=True)
        with self.assertRaises(TaskError):
            self.link.sync(dict(bench, task=report))
        last = self.link.control(task_id, "confirm_pick", "finish", "fixed")
        report["ack_controls"].append(last["command_id"])
        report["hold_sent"] = False
        with self.assertRaises(TaskError):
            self.link.sync(dict(bench, task=report))
        report["hold_sent"] = True
        self.assertEqual(self.link.sync(dict(bench, task=report))["terminal_ack"], task_id)
        record = json.loads(self.records.read_text(encoding="utf-8"))
        self.assertEqual((record["run_type"], record["hold_sent"], record["policy_commands"]), ("real", True, 4))

    def test_bpx_stop_is_dispatched_without_a_confirmation_gate(self):
        bench = dict(self.packet, navigation_mode="bpx_pick", simulation=False)
        self.link.sync(bench)
        order = self.tasks.create("chips_red", "台架", self.link.ready_robot(),
                                  checkpoint="pi05_bpx_full_low_mem/test_run/30000")
        assignment = self.link.sync(bench)["assignment"]
        self.assertEqual(assignment["arm"], "left")
        report = {"task_id": order["task_id"], "arm": "left", "sequence": 1,
                  "phase": "WAITING_OPERATOR", "step": 0, "message": "wait", "prompt_sent": None,
                  "wait": {"command": "confirm_bpx_pick", "gate_id": "start", "station_id": "fixed"}}
        packet = dict(bench, task=report)
        self.link.sync(packet)
        start = self.link.control(order["task_id"], "confirm_bpx_pick", "start", "fixed")
        self.link.last_seen -= 1.1
        stop = self.link.control(order["task_id"], "stop_bpx_pick", None, None)
        self.assertTrue(self.link.status(admin=True)["stop_requested"])
        self.assertEqual(self.link.sync(packet)["controls"], [dict(stop, action="cancel")])
        self.assertNotEqual(start["command_id"], stop["command_id"])
        with self.assertRaises(TaskError):
            self.link.control(order["task_id"], "confirm_bpx_pick", "start", "fixed")
        report.update(phase="CANCELLED", sequence=2, wait=None, ack_controls=[stop["command_id"]])
        self.assertEqual(self.link.sync(packet)["terminal_ack"], order["task_id"])
        self.assertFalse(self.link.status(admin=True)["stop_requested"])
        self.assertFalse(json.loads(self.records.read_text(encoding="utf-8"))["success"])

    def test_delivery_waits_for_both_arrivals_and_records_grasp_and_placement_separately(self):
        worker = dict(self.packet, navigation_mode="bpx_delivery", simulation=False)
        self.link.sync(worker)
        order = self.tasks.create("chips_blue", "分段测试", self.link.ready_robot(), arm="right",
                                  checkpoint="pi05_bpx_cf_ours/run/49999")
        assignment = self.link.sync(worker)["assignment"]
        self.assertEqual(assignment["place_prompt"], "Place the object you are holding on the table.")
        task_id = order["task_id"]
        report = {"task_id": task_id, "arm": "right", "prompt_sent": None, "sequence": 0,
                  "phase": "WAITING_OPERATOR", "step": 0, "message": "wait", "ack_controls": []}

        def send(phase, **fields):
            report.update(phase=phase, sequence=report["sequence"] + 1, **fields)
            return self.link.sync(dict(worker, task=report))

        def gate(action, station):
            return {"command": action, "gate_id": action + "-gate", "station_id": station}

        def confirm(wait):
            command = self.link.control(task_id, wait["command"], wait["gate_id"], wait["station_id"])
            report["ack_controls"].append(command["command_id"])

        accept = gate("confirm_bpx_pick", "fixed")
        shelf = gate("confirm_bpx_shelf", "shelf")
        counter = gate("confirm_bpx_counter", "counter")
        place = gate("confirm_bpx_place", "counter")
        send("WAITING_OPERATOR", wait=accept)
        confirm(accept)
        send("BPX_WAIT_SHELF", wait=shelf)
        with self.assertRaises(TaskError):
            send("BPX_START_POSE", wait=None)
        confirm(shelf)
        send("BPX_START_POSE", wait=None)
        send("VLA_PICK", policy_commands=10, prompt_sent=assignment["prompt"], action_shape=[30, 23])
        send("BPX_WAIT_COUNTER", wait=counter, grasp_held=True, pick_verification="stable_feedback")
        self.assertFalse(self.records.exists())
        with self.assertRaises(TaskError):
            send("VLA_PLACE", wait=None)
        confirm(counter)
        send("VLA_PLACE", wait=place)
        confirm(place)
        with self.assertRaises(TaskError):
            send("DONE", wait=None, place_commands=3, hold_sent=True,
                 place_prompt_sent="Place the object on the shelf.")
        self.assertEqual(send("DONE", place_prompt_sent=assignment["place_prompt"])["terminal_ack"], task_id)
        record = json.loads(self.records.read_text(encoding="utf-8"))
        self.assertEqual((record["vla_prompt"], record["place_prompt"]), (assignment["prompt"], assignment["place_prompt"]))
        self.assertEqual((record["policy_commands"], record["place_commands"]), (10, 3))
        self.assertTrue(record["success"])

    def test_delivery_shares_placement_prompt_but_preserves_grasp_arm(self):
        self.link.sync(dict(self.packet, navigation_mode="bpx_delivery", simulation=False))
        for arm in ("left", "right"):
            with self.subTest(arm=arm):
                manager = TaskManager(self.tasks.products, self.tasks.mock_stations, self.records)
                manager.create("chips_blue", "分段测试", self.link.ready_robot(), arm=arm,
                               checkpoint="pi05_bpx_cf_ours/run/49999")
                assignment = manager.assignment()
                self.assertEqual(assignment["arm"], arm)
                self.assertIn(f"with your {arm} arm.", assignment["prompt"])
                self.assertEqual(assignment["place_prompt"], "Place the object you are holding on the table.")
