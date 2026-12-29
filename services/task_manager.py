import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .llm import ARM_LABELS, PLACE_PROMPTS, PROMPTS


TERMINAL = {"DONE", "FAILED", "CANCELLED"}
SHELVES = {"shelf_1", "shelf_2", "shelf_3"}
BPX_MOTION_MODES = {"bpx_pick", "bpx_delivery"}
STATIONARY_MODES = {"fixed", *BPX_MOTION_MODES}
logger = logging.getLogger(__name__)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def load_products(path):
    products = json.loads(path.read_text(encoding="utf-8"))
    catalog = {p["product_id"]: p for p in products}
    if len(products) != len(PROMPTS) or {k: p.get("prompts") for k, p in catalog.items()} != PROMPTS:
        raise ValueError("products.json 必须包含六种商品各自的左右臂固定指令，共十二条")
    for product in products:
        if product.get("default_arm") not in ARM_LABELS:
            raise ValueError(f"商品默认手臂必须为 left 或 right：{product['product_id']}")
        if product["station_id"] is not None and product["station_id"] not in SHELVES:
            raise ValueError(f"商品货架无效：{product['product_id']}")
        image = product.get("image")
        if image is not None and (not isinstance(image, str) or Path(image).name != image
                                  or "/" in image or "\\" in image or image in {"", ".", ".."}):
            raise ValueError("商品 image 应为 web/images 下的文件名")
    return catalog


class TaskError(ValueError):
    def __init__(self, message, status=409):
        self.status = status
        super().__init__(message)


class TaskManager:
    """Called under RobotConnection.lock, so claims and transitions are atomic."""

    def __init__(self, products, mock_stations, records_file: Path):
        if set(mock_stations) != set(products) or any(s not in SHELVES for s in mock_stations.values()):
            raise ValueError("mock_stations 必须为六种商品配置有效货架")
        self.products = products
        self.mock_stations = mock_stations
        self.records_file = records_file
        self.task = None

    @property
    def active(self):
        return self.task is not None and self.task["phase"] not in TERMINAL

    @staticmethod
    def model_matches(robot, checkpoint):
        mode = robot["navigation_mode"]
        if mode in BPX_MOTION_MODES:
            return bool(checkpoint and checkpoint.startswith("pi05_bpx_")) and not robot["simulation"]
        return mode != "fixed" or (bool(checkpoint) and not robot["simulation"])

    def create(self, product_id, original, robot, arm=None, checkpoint=None):
        if self.active:
            raise TaskError("机器人正在执行订单，请稍后再试。")
        if not robot or not robot["available"]:
            raise TaskError("机器人当前不可接单。", 503)
        product = self.products.get(product_id)
        if not product:
            raise TaskError("所选商品不在菜单中。", 422)
        mode = robot["navigation_mode"]
        fixed = mode in STATIONARY_MODES
        if not self.model_matches(robot, checkpoint):
            raise TaskError("请在管理员页启动与当前模式兼容的 π0.5 检查点。")
        if arm is None:
            arm = "left" if mode in BPX_MOTION_MODES else product["default_arm"]
        if arm not in ARM_LABELS:
            raise TaskError("请选择机器人左臂或右臂。", 422)
        simulation = robot["simulation"]
        station_id = "fixed" if fixed else (self.mock_stations[product_id] if simulation else product["station_id"])
        if station_id is None:
            raise TaskError("该商品尚未配置真实货架，暂时无法下单。")
        self.task = {
            "task_id": uuid4().hex,
            "created_at": utc_now(),
            "original_text": original,
            "product_id": product_id,
            "product_name": product["name"],
            "station_id": station_id,
            "arm": arm,
            "checkpoint": checkpoint,
            "prompt": product["prompts"][arm],
            "navigation_mode": robot["navigation_mode"],
            "simulation": simulation,
            "worker_id": robot["worker_id"],
            "phase": "QUEUED",
            "step": 0,
            "message": "等待机器人接单",
            "sequence": -1,
            "started_clock": time.monotonic(),
            "controls": [],
            "events": [{"at": utc_now(), "message": "订单已创建"}],
        }
        if mode == "bpx_delivery":
            self.task["place_prompt"] = PLACE_PROMPTS[arm]
        return self.customer_task()

    def assignment(self):
        order = {k: self.task[k] for k in ("task_id", "product_id", "station_id", "arm", "prompt",
                                          "simulation", "navigation_mode", "checkpoint")}
        if self.task["navigation_mode"] == "bpx_delivery":
            order["place_prompt"] = self.task["place_prompt"]
        return order

    def customer_task(self):
        if self.task is None:
            return None
        return {k: self.task[k] for k in ("task_id", "created_at", "product_id", "product_name",
                                          "arm", "phase", "step", "message", "navigation_mode")}

    def admin_task(self):
        if self.task is None:
            return None
        return {k: v for k, v in self.task.items() if k not in {"started_clock", "worker_id", "controls"}}

    def expire_unclaimed(self):
        if self.task["phase"] != "QUEUED":
            return
        message = "等待工控机接单超时，订单已失效，请重新下单。"
        self.apply({"phase": "FAILED", "sequence": 0, "step": 0, "message": message,
                    "error": message, "events": self.task["events"] + [{"at": utc_now(), "message": message}]})

    def expire_stationary(self):
        task = self.task
        message = ("工控机离线，请现场核对 BPX 已停用和机械臂状态。" if task["navigation_mode"] in BPX_MOTION_MODES
                   else "工控机离线，只读推理订单已失效。")
        self.apply({**task, "phase": "FAILED", "sequence": task["sequence"] + 1, "wait": None,
                    "message": message, "error": message,
                    "events": task["events"] + [{"at": utc_now(), "message": message}]})

    def apply(self, report):
        task = self.task
        sequence = report["sequence"]
        if sequence <= task["sequence"] or task["phase"] in TERMINAL:
            return
        finished = report["phase"] in TERMINAL
        if finished:
            record = {
                "task_id": task["task_id"], "created_at": task["created_at"],
                "original_text": task["original_text"], "product_id": task["product_id"],
                "arm": task["arm"],
                "checkpoint": task.get("checkpoint"),
                "vla_prompt": report.get("prompt_sent"), "navigation_mode": task["navigation_mode"],
                "place_prompt": report.get("place_prompt_sent"),
                "place_commands": report.get("place_commands"), "grasp_held": report.get("grasp_held"),
                "run_type": ("real_inference" if task["navigation_mode"] == "fixed"
                             else ("simulation" if task["simulation"] else "real")),
                "action_shape": report.get("action_shape"),
                "policy_commands": report.get("policy_commands"),
                "hold_sent": report.get("hold_sent"),
                "pick_started_at": report.get("pick_started_at"),
                "pick_ended_at": report.get("pick_ended_at"),
                "inference_ms": report.get("inference_ms", []),
                "total_seconds": round(time.monotonic() - task["started_clock"], 3),
                "operator_actions": report.get("operator_actions", []),
                "pick_verification": report.get("pick_verification"),
                "success": report["phase"] == "DONE", "result": report["phase"],
                "failure_reason": report.get("error"),
                "safe_recovered": report.get("safe_recovered"),
            }
            try:
                self.records_file.parent.mkdir(parents=True, exist_ok=True)
                with self.records_file.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
            except OSError as exc:
                logger.exception("写入实验记录失败")
                task["record_error"] = "实验记录写入失败，请检查 records_file"
                raise TaskError(task["record_error"], 503) from exc
            task.pop("record_error", None)
            task["controls"].clear()
        for key in ("phase", "step", "message", "sequence", "wait", "target", "inference_ms",
                    "operator_actions", "pick_verification", "events", "error", "prompt_sent",
                    "pick_started_at", "pick_ended_at", "safe_recovered", "action_shape", "policy_commands", "hold_sent",
                    "place_prompt_sent", "place_commands", "grasp_held"):
            if key in report:
                task[key] = report[key]
        acknowledged = set(report.get("ack_controls", []))
        task["controls"][:] = [c for c in task["controls"] if c["command_id"] not in acknowledged]
