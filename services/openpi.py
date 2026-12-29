"""Manage only the OpenPI child launched by this single-process retail server."""

import logging
import os
import shutil
import signal
import subprocess
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from threading import Event, RLock, Thread
from time import monotonic

from .task_manager import TaskError


logger = logging.getLogger(__name__)


class PolicyService:
    def __init__(self, settings, records):
        self.root = Path(settings["checkpoints_dir"]).expanduser().resolve()
        self.project = Path(settings["project_dir"]).expanduser().resolve()
        self.port = int(settings["port"])
        self.devices = str(settings["cuda_visible_devices"])
        self.fraction = float(settings["xla_memory_fraction"])
        self.timeout = float(settings["startup_timeout_seconds"])
        if not (1 <= self.port <= 65535 and 0 < self.fraction <= 1 and 0 < self.timeout <= 3600):
            raise ValueError("请检查 openpi 端口、显存比例和启动超时")
        self.uv = os.path.expanduser(settings.get("uv", "uv"))
        self.log = records / "openpi.log"
        self.selection = records / "openpi-selection.txt"
        self.preferred = settings.get("default_checkpoint")
        if self.selection.is_file():
            self.preferred = self.selection.read_text(encoding="utf-8").strip() or self.preferred
        self.lock = RLock()
        self.wake = Event()
        self.closing = Event()
        self.thread = Thread(target=self._run, name="openpi-policy", daemon=True)
        self.process = None
        self.current = None
        self.pending = None
        self.phase = "checking"
        self.error = ""

    def _checkpoint(self, key):
        parts = key.split("/")
        normal = len(parts) == 3
        selected = len(parts) == 4 and parts[2] == "selected_checkpoints"
        if (not (normal or selected) or not parts[-1].isascii() or not parts[-1].isdigit()
                or any(not p or p.startswith(".") or "\\" in p or ":" in p or "\x00" in p for p in parts)):
            raise TaskError("请选择列表中的 checkpoint。", 422)
        folder = self.root.joinpath(*parts)
        required = [folder / "params", folder / "assets"]
        try:
            valid = folder.resolve().is_relative_to(self.root) and all(
                p.is_dir() and p.resolve().is_relative_to(self.root) for p in required
            )
            if selected:
                valid = valid and (folder / "selection.json").is_file()
        except (OSError, RuntimeError, ValueError):
            valid = False
        if not valid:
            raise TaskError("checkpoint 已移走或缺少 params / assets，请刷新列表。", 422)
        return folder

    def choices(self):
        items = []
        if self.root.is_dir():
            for pattern in ("*/*/*/params", "*/*/selected_checkpoints/*/params"):
                for params in self.root.glob(pattern):
                    key = params.parent.relative_to(self.root).as_posix()
                    try:
                        self._checkpoint(key)
                    except TaskError:
                        continue
                    items.append(key)
        items.sort(key=lambda key: (key.rsplit("/", 1)[0], -int(key.rsplit("/", 1)[1])))
        return {"checkpoints": items, "directory": str(self.root), "preferred": self.preferred}

    def status(self):
        with self.lock:
            return {"phase": self.phase, "current": self.current, "pending": self.pending,
                    "managed": self.process is not None, "port": self.port, "error": self.error,
                    "devices": self.devices, "fraction": self.fraction}

    def allows_order(self, simulation):
        with self.lock:
            if self.phase in ("loading", "stopping", "restoring"):
                return False
            return simulation or self.phase in ("ready", "external")

    def command(self, key):
        folder = self._checkpoint(key)
        if not (self.project / "scripts/serve_policy.py").is_file():
            raise TaskError(f"未找到 {self.project}/scripts/serve_policy.py，请检查 openpi.project_dir。")
        uv = shutil.which(self.uv)
        if not uv:
            raise TaskError("Web 服务找不到 uv，请在 openpi.uv 配置可执行文件路径。")
        return [uv, "run", "scripts/serve_policy.py", f"--port={self.port}", "policy:checkpoint",
                "--policy.config=" + key.split("/")[0], f"--policy.dir={folder}"]

    def request(self, key):
        # Caller holds the same order lock used to admit new tasks.
        with self.lock:
            if self.phase in ("checking", "loading", "stopping", "restoring") or self.closing.is_set():
                raise TaskError("推理服务正在处理上一次操作。")
            if self.phase in ("external", "occupied"):
                raise TaskError("端口已被外部进程占用，请从原启动位置管理该进程。")
            if key is not None:
                if key == self.current and self.phase == "ready":
                    return self.status()
            elif self.process is None:
                raise TaskError("没有由本页面启动的推理进程。")
            self.pending = key
            self.error = ""
            self.phase = "loading" if key else "stopping"
            self.wake.set()
            return self.status()

    def _probe(self):
        # Windows loopback may take two seconds to report ECONNREFUSED.
        conn = HTTPConnection("127.0.0.1", self.port, timeout=3.0 if os.name == "nt" else 0.8)
        try:
            conn.request("GET", "/healthz")
            response = conn.getresponse()
            return "ok" if response.status == 200 and response.read(16).strip() == b"OK" else "occupied"
        except ConnectionRefusedError:
            return "free"
        except (HTTPException, OSError):
            return "occupied"
        finally:
            conn.close()

    def _stop(self):
        child = self.process
        if child is None:
            return
        if child.poll() is None:
            if os.name == "posix":
                # uv and the Python policy share the private session created below.
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            else:
                child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    os.killpg(child.pid, signal.SIGKILL)
                else:
                    child.kill()
                child.wait(timeout=5)
        with self.lock:
            self.process = None
            self.current = None

    def _start(self, key):
        argv = self.command(key)
        # uv can exit slightly before the policy process releases its socket.
        release_deadline = monotonic() + 5
        while self._probe() != "free":
            if monotonic() >= release_deadline or self.closing.wait(0.25):
                raise RuntimeError(f"端口 {self.port} 仍在使用，无法启动模型")
        if self.closing.is_set():
            raise RuntimeError("Web 服务正在退出")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=self.devices,
                   XLA_PYTHON_CLIENT_MEM_FRACTION=str(self.fraction), PYTHONUNBUFFERED="1")
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("ab") as output:
            output.write(f"\n--- {key} ---\n".encode())
            output.flush()
            child = subprocess.Popen(argv, cwd=self.project, env=env, stdin=subprocess.DEVNULL,
                                     stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        with self.lock:
            self.process = child
        deadline = monotonic() + self.timeout
        while not self.closing.wait(0.5):
            if child.poll() is not None:
                raise RuntimeError(f"OpenPI 启动退出，返回码 {child.returncode}，请查看运行日志")
            if self._probe() == "ok" and child.poll() is None:
                with self.lock:
                    self.current = self.preferred = key
                try:
                    tmp = self.selection.with_suffix(".txt.tmp")
                    tmp.write_text(key, encoding="utf-8")
                    tmp.replace(self.selection)
                except OSError:
                    logger.exception("无法保存最近成功启动的模型")
                return
            if monotonic() >= deadline:
                raise TimeoutError("等待模型预热超时，请查看运行日志")
        raise RuntimeError("Web 服务正在退出")

    def _change(self):
        previous, target = self.current, self.pending
        try:
            self._stop()
            if target is not None and not self.closing.is_set():
                self._start(target)
        except Exception as exc:
            with self.lock:
                self.error = str(exc)
            self._stop()
            if previous and target and previous != target and not self.closing.is_set():
                with self.lock:
                    self.phase, self.pending = "restoring", previous
                try:
                    self._start(previous)
                except Exception as restore_error:
                    self._stop()
                    with self.lock:
                        self.error += f"。恢复原模型失败：{restore_error}"
                else:
                    with self.lock:
                        self.error += "。已恢复原模型。"
        with self.lock:
            self.pending = None
            self.phase = "ready" if self.current else "stopped"

    def _refresh(self):
        result = self._probe()
        with self.lock:
            if self.wake.is_set():
                return
            if self.process and self.process.poll() is not None:
                self.error = f"推理进程已退出，返回码 {self.process.returncode}。"
                self.process = self.current = None
            if self.process:
                self.phase = "ready" if result == "ok" else "unhealthy"
            else:
                self.phase = {"free": "stopped", "ok": "external", "occupied": "occupied"}[result]

    def _run(self):
        try:
            while not self.closing.is_set():
                try:
                    if self.wake.is_set():
                        self.wake.clear()
                        self._change()
                    else:
                        self._refresh()
                except Exception as exc:
                    logger.exception("OpenPI 管理操作失败")
                    with self.lock:
                        self.phase, self.pending, self.error = "unhealthy", None, str(exc)
                self.wake.wait(2)
        finally:
            self._stop()

    def close(self):
        self.closing.set()
        self.wake.set()
        self.thread.join()
