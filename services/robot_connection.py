import base64
import binascii
from threading import RLock
from time import monotonic
from uuid import uuid4

from .task_manager import BPX_MOTION_MODES, STATIONARY_MODES, TERMINAL, TaskError, utc_now


CAMERAS = ("head", "left_wrist", "right_wrist")
CONFIRMATIONS = {"confirm_arrival", "confirm_inference", "confirm_bpx_pick", "confirm_pick", "confirm_handover"}
CONFIRMATIONS.update({"confirm_bpx_shelf", "confirm_bpx_counter", "confirm_bpx_place"})
DELIVERY_TRANSITIONS = {
    ("QUEUED", "WAITING_OPERATOR"): None,
    ("WAITING_OPERATOR", "BPX_WAIT_SHELF"): "confirm_bpx_pick",
    ("BPX_WAIT_SHELF", "BPX_START_POSE"): "confirm_bpx_shelf",
    ("BPX_START_POSE", "VLA_PICK"): None,
    ("VLA_PICK", "BPX_WAIT_COUNTER"): None,
    ("BPX_WAIT_COUNTER", "VLA_PLACE"): "confirm_bpx_counter",
    ("VLA_PLACE", "DONE"): "confirm_bpx_place",
}
PROTOCOL_VERSION = 2


class RobotConnection:
    def __init__(self, tasks, timeout):
        self.tasks = tasks
        self.timeout = timeout
        self.robot = None
        self.last_seen = 0.0
        self.previews = {}
        self.preview_versions = {}
        self.preview_until = 0.0
        self.preview_revision = 0
        self.lock = RLock()

    def ready_robot(self):
        # Stop admitting orders as soon as a sync request is overdue.
        if self.robot and monotonic() - self.last_seen <= min(1.0, self.timeout):
            return self.robot
        return None

    def online_robot(self):
        if self.robot and monotonic() - self.last_seen <= self.timeout:
            return self.robot
        return None

    def expire_stationary_if_offline(self):
        if (self.tasks.active and self.tasks.task["navigation_mode"] in STATIONARY_MODES
                and self.online_robot() is None):
            self.tasks.expire_stationary()

    @staticmethod
    def _confirmed(task, report, action):
        wait = task.get("wait") or {}
        return any(control["action"] == action and control["command_id"] in report.get("ack_controls", [])
                   and control["gate_id"] == wait.get("gate_id") for control in task["controls"])

    def _check_bpx_report(self, task, report):
        phase, previous = report["phase"], task["phase"]
        if phase in {"FAILED", "CANCELLED"} or phase == previous:
            return
        if phase == "WAITING_OPERATOR" and previous == "QUEUED":
            return
        if phase == "BPX_START_POSE" and previous == "WAITING_OPERATOR" and self._confirmed(task, report, "confirm_bpx_pick"):
            return
        if phase == "VLA_PICK" and previous == "BPX_START_POSE":
            return
        if (phase == "DONE" and previous == "VLA_PICK" and self._confirmed(task, report, "confirm_pick")
                and (report.get("policy_commands") or 0) > 0 and report.get("hold_sent") is True
                and report.get("action_shape") == [30, 23]):
            return
        raise TaskError("BPX 实机订单阶段或确认与当前任务不一致。")

    def _check_delivery_report(self, task, report):
        phase = report["phase"]
        transition = (task["phase"], phase)
        if phase in {"FAILED", "CANCELLED"} or phase == task["phase"]:
            return
        if transition not in DELIVERY_TRANSITIONS:
            raise TaskError("BPX 送货订单的阶段跳转无效。")
        gate = DELIVERY_TRANSITIONS[transition]
        if gate and not self._confirmed(task, report, gate):
            raise TaskError("当前阶段缺少管理员确认。")
        if phase == "BPX_WAIT_COUNTER":
            verified = report.get("pick_verification") == "stable_feedback" or self._confirmed(task, report, "confirm_pick")
            if not (verified and report.get("grasp_held") and (report.get("policy_commands") or 0) > 0
                    and report["prompt_sent"] == task["prompt"] and report.get("action_shape") == [30, 23]):
                raise TaskError("抓取结束前需要有效动作、抓取判定和持物保持。")
        if phase == "DONE" and not (report.get("hold_sent") and (report.get("place_commands") or 0) > 0
                                    and report.get("place_prompt_sent") == task["place_prompt"]):
            raise TaskError("放置结束前需要有效放置动作和保持回执。")

    def sync(self, packet):
        if packet["protocol_version"] != PROTOCOL_VERSION:
            raise TaskError("工控机协议版本不匹配，请更新服务器和工控机到支持左右臂的版本")
        with self.lock:
            self.expire_stationary_if_offline()
            worker_id = packet["worker_id"]
            report = packet["task"]
            task = self.tasks.task
            current = self.online_robot()
            if (self.tasks.active and worker_id != task["worker_id"]) or (
                    current and current["worker_id"] != worker_id):
                raise TaskError("另一台工控机已连接或仍持有活动订单")
            if self.tasks.active and (packet["navigation_mode"] != task["navigation_mode"]
                                      or packet["simulation"] != task["simulation"]):
                raise TaskError("活动订单期间不能切换运行模式")

            reply = {"protocol_version": PROTOCOL_VERSION, "assignment": None, "controls": [],
                     "terminal_ack": None, "accepted": True}
            if report:
                if not task or report["task_id"] != task["task_id"] or worker_id != task["worker_id"]:
                    reply["accepted"] = False
                    # A restarted server can acknowledge completed recovery without claiming a task.
                    if report["phase"] in TERMINAL:
                        reply["terminal_ack"] = report["task_id"]
                    return reply
                sent = report["prompt_sent"]
                if (report["arm"] != task["arm"] or sent not in (None, task["prompt"])
                        or (report["phase"] == "DONE" and sent is None)):
                    raise TaskError("工控机上报的手臂或抓取指令与订单不一致")
                if report.get("place_prompt_sent") not in (None, task.get("place_prompt")):
                    raise TaskError("工控机上报的放置指令与订单不一致")
                if task["navigation_mode"] == "fixed" and task["phase"] not in TERMINAL:
                    phase = report["phase"]
                    if phase not in TERMINAL | {"WAITING_OPERATOR", "VLA_INFERENCE"}:
                        raise TaskError("只读订单不支持当前任务阶段")
                    if phase == "VLA_INFERENCE" and task["phase"] != phase:
                        wait = task.get("wait") or {}
                        if not any(control["action"] == "confirm_inference"
                                   and control["command_id"] in report.get("ack_controls", [])
                                   and control["gate_id"] == wait.get("gate_id") for control in task["controls"]):
                            raise TaskError("只读订单缺少管理员确认")
                    if phase == "DONE" and (task["phase"] != "VLA_INFERENCE" or report.get("action_shape") != [30, 23]):
                        raise TaskError("只读订单未经过确认阶段或缺少 30×23 推理结果")
                if task["navigation_mode"] == "bpx_pick" and task["phase"] not in TERMINAL:
                    self._check_bpx_report(task, report)
                if task["navigation_mode"] == "bpx_delivery" and task["phase"] not in TERMINAL:
                    self._check_delivery_report(task, report)
                self.tasks.apply(report)
                if report["phase"] in TERMINAL:
                    reply["terminal_ack"] = report["task_id"]
            elif self.tasks.active and task["phase"] == "QUEUED":
                if monotonic() - task["started_clock"] > self.timeout:
                    # A worker reporting idle never took ownership of the stale order.
                    self.tasks.expire_unclaimed()
                elif packet["available"]:
                    reply["assignment"] = self.tasks.assignment()
            elif self.tasks.active:
                reply["accepted"] = False
                return reply

            if not current or current["worker_id"] != worker_id:
                self.previews = {}
            self.robot = {k: packet[k] for k in ("worker_id", "navigation_mode", "simulation",
                                                  "available", "detail")}
            self.last_seen = monotonic()
            if "previews" in packet:
                self._set_previews(self._decode_previews(packet["previews"]), lifetime=2.0)
            if self.tasks.active:
                stop = self._pending_stop(task)
                # The original BPX worker also handles this gate-free cancel command.
                reply["controls"] = [dict(stop, action="cancel")] if stop else list(task["controls"])
            return reply

    def status(self, admin=False):
        with self.lock:
            self.expire_stationary_if_offline()
            robot = self.ready_robot()
            age = round(monotonic() - self.last_seen, 1) if self.robot else None
            data = {
                "connected": robot is not None,
                "reconnecting": robot is None and age is not None and age <= max(15, self.timeout),
                "available": bool(robot and robot["available"] and not self.tasks.active),
                "simulation": self.robot["simulation"] if self.robot else None,
                "task": self.tasks.customer_task(),
            }
            if admin:
                data["robot"] = self.robot
                data["last_sync_seconds"] = age
                data["task"] = self.tasks.admin_task()
                data["stop_requested"] = bool(self.tasks.active and self._pending_stop(self.tasks.task))
                data["cameras"] = [name for name in CAMERAS if name in self._live_previews()]
            return data

    @staticmethod
    def _pending_stop(task):
        return next((control for control in task["controls"] if control["action"] == "stop_bpx_pick"), None)

    def control(self, task_id, command, gate_id, station_id):
        with self.lock:
            self.expire_stationary_if_offline()
            task = self.tasks.task
            if not self.tasks.active or task["task_id"] != task_id:
                raise TaskError("当前任务已结束或变更。")
            stop = self._pending_stop(task)
            if command == "stop_bpx_pick":
                if task["navigation_mode"] not in BPX_MOTION_MODES:
                    raise TaskError("停止控制只适用于 BPX 实机订单。")
                if stop:
                    return stop
                gate_id = station_id = None
            elif stop:
                raise TaskError("正在等待工控机停止控制。")
            elif not self.ready_robot():
                raise TaskError("机器人未连接。")
            if command in CONFIRMATIONS:
                wait = task.get("wait")
                if not wait or command != wait["command"] or gate_id != wait["gate_id"]:
                    raise TaskError("确认窗口已变更，请核对最新任务阶段。")
                if station_id != wait.get("station_id"):
                    raise TaskError("确认的站点与当前目标不一致。")
            elif command == "pause" and task["phase"] == "PAUSED":
                raise TaskError("机器人已暂停。")

            for pending in task["controls"]:
                if pending["action"] == command and pending["gate_id"] == gate_id:
                    return pending
            entry = {"command_id": uuid4().hex, "task_id": task_id, "action": command,
                     "gate_id": gate_id, "station_id": station_id, "requested_at": utc_now()}
            task["controls"].append(entry)
            return entry

    def _decode_previews(self, previews):
        result = {}
        for name in CAMERAS:
            encoded = previews.get(name)
            if not encoded or len(encoded) > 280_000:
                continue
            try:
                data = base64.b64decode(encoded, validate=True)
            except (ValueError, binascii.Error):
                continue
            if data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"):
                result[name] = data
        return result

    def _set_previews(self, previews, lifetime):
        self.preview_revision += 1
        self.preview_versions = {
            name: self.preview_versions[name] if frame == self.previews.get(name) else self.preview_revision
            for name, frame in previews.items()
        }
        self.previews = previews
        self.preview_until = monotonic() + lifetime

    def upload_previews(self, worker_id, previews):
        frames = self._decode_previews(previews)
        with self.lock:
            robot = self.ready_robot()
            if not robot or robot["worker_id"] != worker_id:
                raise TaskError("预览上传需要当前工控机的有效心跳。")
            self._set_previews(frames, lifetime=0.75)

    def _live_previews(self):
        if self.ready_robot() and monotonic() < self.preview_until:
            return self.previews
        return {}

    def camera_frame(self, name):
        with self.lock:
            return self._live_previews().get(name), self.preview_versions.get(name)

    def camera(self, name):
        return self.camera_frame(name)[0]
