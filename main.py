import argparse
import json
import os
import secrets
import socket
from contextlib import asynccontextmanager
from ipaddress import IPv4Address
from pathlib import Path
from typing import Annotated, Literal

import uvicorn
import yaml
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from services.llm import IntentError, MockLLM, OrderIntent, QwenLLM
from services.openpi import PolicyService
from services.robot_connection import RobotConnection
from services.task_manager import TaskError, TaskManager, load_products


ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
LOCAL_TOKEN = "local-demo-robot"
NO_CACHE = {"Cache-Control": "no-store"}


class Order(BaseModel):
    product_id: str | None = Field(default=None, max_length=80)
    text: str | None = Field(default=None, max_length=300)
    quantity: int = Field(default=1, strict=True, ge=1)


class Report(BaseModel):
    task_id: str
    arm: Literal["left", "right"] | None = None
    sequence: int
    phase: Literal["NAV_TO_SHELF", "CONFIRM_BASE_STOPPED", "VLA_PICK", "VLA_INFERENCE", "BPX_START_POSE", "VERIFY_PICK",
                   "ARM_TRANSPORT_HOLD", "NAV_TO_COUNTER", "PRODUCT_HANDOVER", "DONE",
                   "PAUSED", "FAILED", "CANCELLED", "WAITING_OPERATOR", "BPX_WAIT_SHELF", "BPX_WAIT_COUNTER", "VLA_PLACE"]
    step: int = Field(ge=0, le=5)
    message: str
    target: str | None = None
    wait: dict | None = None
    error: str | None = None
    prompt_sent: str | None = None
    place_prompt_sent: str | None = None
    place_commands: int | None = Field(default=None, ge=0)
    grasp_held: bool | None = None
    action_shape: list[int] | None = None
    policy_commands: int | None = Field(default=None, ge=0)
    hold_sent: bool | None = None
    pick_started_at: str | None = None
    pick_ended_at: str | None = None
    pick_verification: str | None = None
    safe_recovered: bool | None = None
    inference_ms: list[float] = Field(default_factory=list)
    events: list[dict] = Field(default_factory=list)
    operator_actions: list[dict] = Field(default_factory=list)
    ack_controls: list[str] = Field(default_factory=list)


class RobotPacket(BaseModel):
    worker_id: str = Field(min_length=8, max_length=64)
    protocol_version: int = Field(default=1, strict=True)
    navigation_mode: Literal["mock", "manual", "external", "fixed", "bpx_pick", "bpx_delivery"]
    simulation: bool
    available: bool
    detail: str = ""
    task: Report | None = None
    previews: dict[str, str] = Field(default_factory=dict)


class CameraPacket(BaseModel):
    worker_id: str = Field(min_length=8, max_length=64)
    previews: dict[Literal["head", "left_wrist", "right_wrist"], str]


class Control(BaseModel):
    task_id: str
    action: Literal["confirm_arrival", "confirm_inference", "confirm_bpx_pick", "confirm_pick", "confirm_handover",
                    "confirm_bpx_shelf", "confirm_bpx_counter", "confirm_bpx_place", "pause", "cancel", "stop_bpx_pick"]
    gate_id: str | None = None
    station_id: str | None = None


class ModelChange(BaseModel):
    action: Literal["load", "stop"]
    checkpoint: str | None = Field(default=None, max_length=640)


def create_app(config):
    catalog = load_products(ROOT / config.get("products_file", "products.json"))
    records = ROOT / config["records_file"]
    manager = TaskManager(catalog, config["mock_stations"], records)
    connection = RobotConnection(manager, config["robot_timeout_seconds"])
    settings = config.get("openpi")
    if settings is None:
        settings = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["openpi"]
    policy = PolicyService(settings, records.parent)
    mode = config["llm_mode"]
    if mode not in {"mock", "qwen"}:
        raise ValueError("llm_mode 必须为 mock 或 qwen")
    llm = MockLLM(catalog) if mode == "mock" else QwenLLM(config["qwen"], catalog)
    auth_mode = config.get("robot_auth", "token")
    robot_allowed_ip = config.get("robot_allowed_ip")
    if auth_mode == "ip":
        if not robot_allowed_ip or not isinstance(robot_allowed_ip, str):
            raise ValueError("IP 模式须指定唯一的 robot_allowed_ip")
        robot_allowed_ip = str(IPv4Address(robot_allowed_ip))
        robot_token = None
    elif auth_mode == "token":
        robot_token = os.getenv("RETAIL_ROBOT_TOKEN") or config.get("robot_token")
        if not robot_token:
            raise ValueError("令牌模式须配置 robot_token；实验室请使用最新 config.lan.yaml")
    else:
        raise ValueError("robot_auth 必须为 ip 或 token")
    admin_user = config["admin_user"]
    admin_password = os.getenv("RETAIL_ADMIN_PASSWORD") or config["admin_password"]
    generated_password = None
    if not admin_password:
        generated_password = admin_password = secrets.token_urlsafe(14)
    basic = HTTPBasic(realm="Retail Robot")

    @asynccontextmanager
    async def lifespan(app):
        policy.thread.start()
        try:
            yield
        finally:
            policy.close()

    app = FastAPI(title="机器人零售 Demo", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.generated_admin_password = generated_password
    app.mount("/images", StaticFiles(directory=WEB / "images"), name="images")

    def admin_auth(credentials: Annotated[HTTPBasicCredentials, Depends(basic)]):
        user_ok = secrets.compare_digest(credentials.username.encode(), admin_user.encode())
        pass_ok = secrets.compare_digest(credentials.password.encode(), admin_password.encode())
        if not (user_ok and pass_ok):
            raise HTTPException(401, "管理员验证失败", headers={"WWW-Authenticate": 'Basic realm="Retail Robot"'})

    def robot_auth(request: Request, x_robot_token: Annotated[str, Header()] = ""):
        host = request.client.host if request.client else ""
        if robot_allowed_ip and host != robot_allowed_ip:
            raise HTTPException(403, "该地址不是已配置的工控机")
        if auth_mode == "ip":
            return
        if robot_token == LOCAL_TOKEN and host not in {"127.0.0.1", "::1"}:
            raise HTTPException(403, "跨机器连接请先配置独立的机器人令牌")
        if not secrets.compare_digest(x_robot_token.encode(), robot_token.encode()):
            raise HTTPException(401, "机器人令牌无效")

    @app.exception_handler(TaskError)
    async def task_error(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=exc.status)

    @app.get("/")
    def customer_page():
        return FileResponse(WEB / "index.html")

    @app.get("/admin", dependencies=[Depends(admin_auth)])
    def admin_page():
        return FileResponse(WEB / "admin.html", headers=NO_CACHE)

    @app.get("/style.css")
    def stylesheet():
        return FileResponse(WEB / "style.css")

    @app.get("/app.js")
    def javascript():
        return FileResponse(WEB / "app.js")

    @app.get("/api/products")
    def products():
        return [
            {"product_id": p["product_id"], "name": p["name"], "theme": p["theme"],
             "image": "images/" + p["image"] if p.get("image") else None}
            for p in catalog.values()
        ]

    @app.get("/api/status")
    def status(response: Response):
        response.headers.update(NO_CACHE)
        return site_status()

    def site_status(admin=False):
        with connection.lock:
            data = connection.status(admin=admin)
            if admin:
                data["openpi"] = policy.status()
                data["openpi"]["order_active"] = manager.active
            if data["available"] and not policy.allows_order(data["simulation"]):
                data["available"] = False
            robot = connection.ready_robot()
            if data["available"] and not manager.model_matches(robot, policy.status()["current"]):
                data["available"] = False
            return data

    @app.post("/api/orders", status_code=201)
    def order(body: Order):
        text = (body.text or "").strip()
        if bool(body.product_id) == bool(text):
            raise HTTPException(422, "请选择一件商品，或者输入自然语言订单。")
        if body.quantity != 1:
            raise HTTPException(422, "当前每单只支持一件商品。")
        with connection.lock:
            connection.expire_stationary_if_offline()
            robot = connection.ready_robot()
            if manager.active:
                raise TaskError("机器人正在执行订单，请稍后再试。")
            if not robot or not robot["available"]:
                raise TaskError("机器人当前不可接单。", 503)
            if not policy.allows_order(robot["simulation"]):
                raise TaskError("推理服务暂未就绪，请稍后再试。", 503)
        try:
            intent = OrderIntent(body.product_id, None) if body.product_id else llm.parse(text)
        except IntentError as exc:
            status_code = 502 if exc.code in {"model_unavailable", "invalid_model_response"} else 422
            raise HTTPException(status_code, {"message": str(exc), "code": exc.code}) from exc
        with connection.lock:
            original = text or catalog.get(intent.product_id, {}).get("name", "")
            robot = connection.ready_robot()
            if robot and not policy.allows_order(robot["simulation"]):
                raise TaskError("推理服务暂未就绪，请稍后再试。", 503)
            checkpoint = policy.status()["current"] if robot and not robot["simulation"] else None
            return manager.create(intent.product_id, original, robot, intent.arm, checkpoint)

    @app.get("/api/admin/status", dependencies=[Depends(admin_auth)])
    def admin_status(response: Response):
        response.headers.update(NO_CACHE)
        return site_status(admin=True)

    @app.get("/api/admin/openpi", dependencies=[Depends(admin_auth)])
    def checkpoints(response: Response):
        response.headers.update(NO_CACHE)
        return policy.choices()

    @app.post("/api/admin/openpi", dependencies=[Depends(admin_auth)], status_code=202)
    def change_model(body: ModelChange, x_retail_admin: Annotated[str, Header()] = ""):
        if x_retail_admin != "1":
            raise HTTPException(403, "请从管理员页面提交模型请求")
        if (body.action == "load") != bool(body.checkpoint):
            raise HTTPException(422, "请核对模型操作与选中的 checkpoint。")
        if body.action == "load":
            # Check the filesystem before taking the robot heartbeat lock.
            policy.command(body.checkpoint)
        with connection.lock:
            if manager.active:
                raise TaskError("当前订单未结束，无法更改推理服务。")
            return policy.request(body.checkpoint if body.action == "load" else None)

    @app.get("/api/admin/openpi/log", dependencies=[Depends(admin_auth)])
    def model_log(response: Response):
        response.headers.update(NO_CACHE)
        try:
            with policy.log.open("rb") as log:
                end = log.seek(0, os.SEEK_END)
                start = max(0, end - 128 * 1024)
                log.seek(max(0, start - 1))
                if start and log.read(1) != b"\n":
                    log.readline(end - start)
                lines = log.read(end - log.tell()).splitlines(keepends=True)
                # This is the expected HTTP response to our /healthz check.
                health_line = b"INFO:websockets.server:connection rejected (200 OK)"
                tail = b"".join(line for line in lines if line.rstrip() != health_line)
                if len(tail) > 8192:
                    tail = tail[-8192:]
                    _, _, rest = tail.partition(b"\n")
                    tail = rest or tail
                return {"log": tail.decode("utf-8", errors="replace")}
        except FileNotFoundError:
            return {"log": ""}

    @app.post("/api/admin/control", dependencies=[Depends(admin_auth)])
    def control(body: Control, x_retail_admin: Annotated[str, Header()] = ""):
        if x_retail_admin != "1":
            raise HTTPException(403, "请从管理员页面提交控制请求")
        return connection.control(body.task_id, body.action, body.gate_id, body.station_id)

    @app.get("/api/admin/cameras/{name}", dependencies=[Depends(admin_auth)])
    def camera(name: str, if_none_match: Annotated[str, Header()] = ""):
        data, revision = connection.camera_frame(name)
        if data is None:
            raise HTTPException(404, "当前无相机预览")
        etag = f'"{revision}"'
        headers = {**NO_CACHE, "ETag": etag}
        if if_none_match == etag:
            return Response(status_code=304, headers=headers)
        return Response(data, media_type="image/jpeg", headers=headers)

    @app.post("/api/robot/previews", status_code=204, dependencies=[Depends(robot_auth)])
    def upload_previews(body: CameraPacket):
        connection.upload_previews(body.worker_id, body.previews)
        return Response(status_code=204)

    @app.post("/api/robot/sync", dependencies=[Depends(robot_auth)])
    def sync(body: RobotPacket):
        if not body.simulation and robot_token == LOCAL_TOKEN:
            raise HTTPException(403, "真实模式需要独立的机器人令牌")
        packet = body.model_dump(exclude={"previews"})
        if "previews" in body.model_fields_set:
            packet["previews"] = body.previews
        return connection.sync(packet)

    return app


def print_addresses(host, port):
    if host == "0.0.0.0":
        candidates = {"127.0.0.1"}
        try:
            candidates.update(socket.gethostbyname_ex(socket.gethostname())[2])
        except OSError:
            pass
    else:
        candidates = {host}
    for address in sorted(candidates):
        print(f"顾客 http://{address}:{port}/   管理 http://{address}:{port}/admin", flush=True)


def main():
    parser = argparse.ArgumentParser(description="启动机器人零售服务器")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--check-qwen", metavar="订单内容", help="单次调用配置的真实 Qwen 服务，只显示解析结果")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.check_qwen is not None:
        catalog = load_products(ROOT / config.get("products_file", "products.json"))
        try:
            intent = QwenLLM(config["qwen"], catalog).parse(args.check_qwen)
        except IntentError as exc:
            cause = f" ({exc.__cause__})" if exc.__cause__ else ""
            parser.exit(1, f"{config['qwen']['url']} {exc.code}: {exc}{cause}\n")
        product = catalog[intent.product_id]
        arm = intent.arm or product["default_arm"]
        print(json.dumps({"model": config["qwen"]["model"], "product_id": intent.product_id,
                          "arm": arm, "prompt": product["prompts"][arm]}, ensure_ascii=False))
        return
    app = create_app(config)
    print_addresses(config["host"], config["port"])
    if app.state.generated_admin_password:
        print(f"管理员账号 {config['admin_user']}，本次启动口令 {app.state.generated_admin_password}", flush=True)
    uvicorn.run(app, host=config["host"], port=config["port"], proxy_headers=False)


if __name__ == "__main__":
    main()
