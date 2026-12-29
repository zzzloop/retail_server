"use strict";

const $ = (selector) => document.querySelector(selector);
const terminal = new Set(["DONE", "FAILED", "CANCELLED"]);
const arms = { left: "左臂", right: "右臂" };
const modes = { mock: "模拟导航", manual: "人工遥控", external: "外接自动导航", fixed: "固定台架",
  bpx_pick: "固定台架", bpx_delivery: "手动移动 · 分段调试" };
const stations = { counter: "前台 A", shelf_1: "货架 B1", shelf_2: "货架 B2", shelf_3: "货架 B3" };
const phases = {
  QUEUED: "等待接单", NAV_TO_SHELF: "前往货架", CONFIRM_BASE_STOPPED: "确认底盘驻停",
  VLA_PICK: "抓取商品", VERIFY_PICK: "复核抓取结果", ARM_TRANSPORT_HOLD: "运输姿态保持",
  VLA_INFERENCE: "π0.5 只读推理",
  BPX_START_POSE: "BPX 双臂回位",
  BPX_WAIT_SHELF: "等待手动到达货架", BPX_WAIT_COUNTER: "持物保持 · 等待返回前台", VLA_PLACE: "放置商品",
  NAV_TO_COUNTER: "返回前台", PRODUCT_HANDOVER: "交付商品", WAITING_OPERATOR: "等待操作员",
  PAUSED: "已暂停", DONE: "已完成", FAILED: "失败", CANCELLED: "已取消",
};

async function api(path, options, timeoutMs = 5000) {
  const abort = new AbortController();
  const timeout = setTimeout(() => abort.abort(), timeoutMs);
  try {
    const response = await fetch(path, { cache: "no-store", ...options, signal: abort.signal });
    const result = await response.json();
    if (!response.ok) {
      const detail = result.detail;
      const message = typeof detail === "string" ? detail : detail?.message;
      throw new Error(message || "当前请求未完成，请稍后再试。");
    }
    return result;
  } finally {
    clearTimeout(timeout);
  }
}

function put(node, value) {
  if (node.textContent !== value) node.textContent = value;
}

function notice(node, value, error = false) {
  put(node, value || "");
  node.hidden = !value;
  node.classList.toggle("issue", error);
}

function connection(data) {
  const node = $("#connection");
  const active = data.task && !terminal.has(data.task.phase);
  node.dataset.state = data.connected ? "online" : data.reconnecting ? "waiting" : "offline";
  let label = data.reconnecting ? "机器人重连中" : "机器人离线";
  if (data.reconnecting && data.last_sync_seconds != null) label += " · " + data.last_sync_seconds + " 秒";
  if (data.webUnavailable) label = "网页连接中断";
  if (data.connected) {
    label = data.available ? "机器人可接单" : active ? "机器人执行中" : "机器人在线 · 暂不可接单";
    if (data.simulation) label += " · 模拟";
  }
  put(node, label);
}

function poll(path, render) {
  async function refresh() {
    try {
      render(await api(path));
    } catch {
      render({ connected: false, available: false, webUnavailable: true });
    } finally {
      setTimeout(refresh, 1000);
    }
  }
  refresh();
}

function progress(task) {
  put($("#task-item"), task?.product_name || "暂无订单");
  const stationary = ["fixed", "bpx_pick", "bpx_delivery"].includes(task?.navigation_mode);
  $("#steps").hidden = stationary;
  document.querySelectorAll("#steps li").forEach((li, i) => {
    const step = task?.step || 0;
    li.classList.toggle("active", step === i + 1);
    li.classList.toggle("done", step > i + 1 || task?.phase === "DONE");
    if (step === i + 1) li.setAttribute("aria-current", "step");
    else li.removeAttribute("aria-current");
  });
  const error = task?.phase === "FAILED" || task?.phase === "CANCELLED";
  const manual = task?.phase === "WAITING_OPERATOR" || task?.phase === "PAUSED";
  const message = manual && !stationary ? phases[task.phase] : task?.message;
  notice($("#task-notice"), message, error);
}

function productCard(product, choose) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "product";
  button.dataset.theme = product.theme;
  button.dataset.product = product.product_id;
  button.setAttribute("aria-pressed", "false");
  const art = document.createElement("span");
  art.className = "product-art";
  art.setAttribute("aria-hidden", "true");
  const illustration = document.createElement("span");
  const chips = product.product_id.startsWith("chips_");
  illustration.className = chips ? "package" : "package bottle";
  const badge = document.createElement("span");
  badge.className = "package-label";
  badge.textContent = chips ? "薯片" : product.product_id === "water_soluble_c100" ? "C100" : "维他";
  illustration.append(badge);
  art.append(illustration);
  if (product.image) {
    const img = document.createElement("img");
    img.alt = "";
    img.addEventListener("load", () => { illustration.hidden = true; });
    img.addEventListener("error", () => { img.hidden = true; illustration.hidden = false; });
    img.src = product.image;
    art.append(img);
  }
  const name = document.createElement("span");
  name.className = "product-name";
  name.textContent = product.name;
  button.append(art, name);
  button.addEventListener("click", () => choose(product));
  return button;
}

function customer() {
  let selected = null;
  let online = false;
  let sending = false;
  const input = $("#order-text");
  const submit = $("#submit");
  const output = $("#order-notice");

  function selection() {
    document.querySelectorAll(".product").forEach((card) => {
      card.setAttribute("aria-pressed", String(card.dataset.product === selected?.product_id));
    });
    put($("#selection"), selected ? selected.name : "每单一件商品");
    submit.disabled = sending || !online || (!selected && !input.value.trim());
  }

  function choose(product) {
    selected = selected?.product_id === product.product_id ? null : product;
    input.value = "";
    notice(output, "");
    selection();
  }

  api("api/products").then((products) => {
    $("#products").replaceChildren(...products.map((p) => productCard(p, choose)));
  }).catch(() => { notice($("#catalog-error"), "商品加载失败，请刷新页面。", true); });

  input.addEventListener("input", () => {
    selected = null;
    notice(output, "");
    selection();
  });

  $("#order-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    if (sending || !online) return;
    const body = selected ? { product_id: selected.product_id } : { text: input.value.trim() };
    if (!body.product_id && !body.text) return;
    sending = true;
    selection();
    notice(output, "正在提交订单…");
    try {
      const task = await api("api/orders", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
      }, 25000);
      progress(task);
      online = false;
      selected = null;
      input.value = "";
      notice(output, body.text && arms[task.arm] ? "订单已提交，将使用" + arms[task.arm] + "。" : "订单已提交。");
    } catch (error) {
      notice(output, error.name === "AbortError" ? "提交超时，请查看订单进度。" : error.message, true);
    } finally {
      sending = false;
      selection();
    }
  });

  poll("api/status", (data) => {
    connection(data);
    online = data.available;
    if ("task" in data) progress(data.task);
    selection();
  });
}

function modelPanel() {
  const select = $("#checkpoint");
  const load = $("#load-model");
  const stop = $("#stop-model");
  const refresh = $("#rescan");
  const log = $("#policy-log");
  const output = $("#policy-output");
  const info = $("#policy-notice");
  const labels = {
    checking: "检查中", stopped: "已停止", loading: "启动和预热中", restoring: "恢复原模型中",
    stopping: "停止中", ready: "已就绪", unhealthy: "健康检查异常",
    external: "外部服务在线", occupied: "端口已占用",
  };
  let model;
  let sending = false;
  let readingLog = false;

  function buttons() {
    const owned = Boolean(model?.managed);
    const locked = sending || !model || model.order_active ||
      !["ready", "stopped", "unhealthy"].includes(model.phase);
    select.disabled = sending || !select.value;
    load.disabled = locked || !select.value || (model.phase === "ready" && select.value === model.current);
    stop.disabled = locked || !owned;
    put(load, owned ? "切换模型" : "启动模型");
  }

  async function scan() {
    refresh.disabled = true;
    try {
      const data = await api("api/admin/openpi", {}, 15000);
      const keys = data.checkpoints;
      const selected = [select.value, model?.current, data.preferred, keys[0]].find(k => keys.includes(k));
      select.replaceChildren(...keys.map(key => {
        const parts = key.split("/");
        return new Option(parts.pop() + " · " + parts.join("/"), key);
      }));
      if (selected) select.value = selected;
      else select.add(new Option("未发现有效检查点", ""));
      put($("#model-directory"), data.directory + " · " + keys.length + " 个检查点");
      notice(info, "");
    } catch (error) {
      notice(info, error.message, true);
    } finally {
      refresh.disabled = false;
      buttons();
    }
  }

  async function readLog() {
    if (!log.open || readingLog) return;
    readingLog = true;
    try {
      const data = await api("api/admin/openpi/log");
      const follow = !output.textContent || output.scrollHeight - output.scrollTop - output.clientHeight < 30;
      put(output, data.log || "暂无启动日志");
      if (follow) output.scrollTop = output.scrollHeight;
    } catch (error) {
      put(output, error.message);
    } finally {
      readingLog = false;
    }
  }

  async function change(action) {
    if (!model || sending) return;
    const body = { action };
    if (action === "load") body.checkpoint = select.value;
    if (model.managed) {
      const message = action === "stop" ? "停止当前 π0.5 服务？" : "停止当前模型并加载 " + select.value + "？";
      if (!window.confirm(message)) return;
    }
    sending = true;
    buttons();
    try {
      model = await api("api/admin/openpi", {
        method: "POST", headers: { "Content-Type": "application/json", "X-Retail-Admin": "1" },
        body: JSON.stringify(body),
      });
      notice(info, "");
    } catch (error) {
      notice(info, error.message, true);
    } finally {
      sending = false;
      buttons();
    }
  }

  refresh.addEventListener("click", scan);
  select.addEventListener("change", buttons);
  load.addEventListener("click", () => change("load"));
  stop.addEventListener("click", () => change("stop"));
  log.addEventListener("toggle", readLog);
  scan();

  return (data) => {
    model = data.openpi;
    buttons();
    const state = $("#policy-state");
    if (!model) {
      put(state, "状态未知");
      return;
    }
    state.dataset.phase = model.phase;
    put(state, labels[model.phase] || "状态未知");
    let live = model.current || "尚未加载模型";
    if (model.pending) live = "正在加载 " + model.pending;
    if (model.phase === "external" || model.phase === "occupied") {
      live = "端口由外部进程使用。请在原启动位置停止服务后再切换。";
    }
    put($("#policy-live"), live);
    const meta = ["GPU " + model.devices, "显存比例 " + Math.round(model.fraction * 100) + "%", "端口 " + model.port];
    if (data.simulation) meta.push("当前订单使用模拟抓取");
    if (data.robot?.navigation_mode === "fixed") meta.push("实机观测 · 只读推理");
    if (data.robot?.navigation_mode === "bpx_pick") meta.push("固定台架 · 单臂实机抓取");
    if (data.robot?.navigation_mode === "bpx_delivery") meta.push("分段调试 · 单臂抓取和放置");
    if (model.order_active) meta.push("订单结束后可切换");
    put($("#policy-meta"), meta.join(" · "));
    notice($("#policy-error"), model.error, true);
    readLog();
  };
}

function admin() {
  const showModel = modelPanel();
  let latest = {};
  let pending = false;
  let stopPending = false;
  let stopTaskId = "";
  let noticeTaskId = "";
  let dispatched = "";
  const controls = [...document.querySelectorAll("[data-control]")];
  const output = $("#control-notice");
  const modeNote = $("#control-mode-note");

  function updateButtons() {
    const task = latest.task;
    const mode = task?.navigation_mode || latest.robot?.navigation_mode;
    const bpxMotion = mode === "bpx_pick" || mode === "bpx_delivery";
    const active = task && !terminal.has(task.phase);
    const stopping = latest.stop_requested || stopTaskId === task?.task_id;
    const currentKey = task ? task.task_id + "/" + task.phase + "/" + (task.wait?.gate_id || "") : "";
    for (const button of controls) {
      const action = button.dataset.control;
      if (action.startsWith("confirm_")) {
        if (mode === "fixed") button.hidden = action !== "confirm_inference";
        else if (bpxMotion) button.hidden = action !== task?.wait?.command;
        else button.hidden = action === "confirm_inference" || action.startsWith("confirm_bpx_");
        if (action === "confirm_bpx_pick") put(button, mode === "bpx_delivery" ? "确认接单" : "启动策略控制");
        if (action === "confirm_pick") {
          put(button, mode === "bpx_delivery" ? "人工确认抓稳并保持" :
            mode === "bpx_pick" ? "确认抓稳并停止策略" : "确认抓取及撤离");
        }
      } else if (action === "stop_bpx_pick") {
        button.hidden = !bpxMotion;
        button.disabled = !active || stopPending || stopping;
        continue;
      } else {
        button.hidden = bpxMotion;
      }
      const ready = action === "pause" ? task?.phase !== "PAUSED" :
        action === "cancel" || action === "stop_bpx_pick" || task?.wait?.command === action;
      button.disabled = !active || !latest.connected || !ready || pending || stopPending || stopping ||
        dispatched === currentKey + "/" + action;
    }
  }

  for (const button of controls) {
    button.addEventListener("click", async () => {
      const task = latest.task;
      if (!task || button.disabled) return;
      const action = button.dataset.control;
      const isStop = action === "stop_bpx_pick";
      const gate = action.startsWith("confirm_") ? task.wait : null;
      if (action === "confirm_inference" && !window.confirm(gate.label)) return;
      if (isStop) stopPending = true;
      else pending = true;
      updateButtons();
      try {
        await api("api/admin/control", {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Retail-Admin": "1" },
          body: JSON.stringify({ task_id: task.task_id, action, gate_id: gate?.gate_id, station_id: gate?.station_id }),
        });
        if (latest.task?.task_id !== task.task_id) return;
        noticeTaskId = task.task_id;
        if (isStop) {
          stopTaskId = task.task_id;
          notice(output, "已请求停止控制，等待工控机确认。");
        } else if (!stopPending && stopTaskId !== task.task_id) {
          dispatched = task.task_id + "/" + task.phase + "/" + (task.wait?.gate_id || "") + "/" + action;
          notice(output, "指令已提交，等待工控机处理。");
        }
      } catch (error) {
        if (latest.task?.task_id === task.task_id && (isStop || (!stopPending && stopTaskId !== task.task_id))) {
          noticeTaskId = task.task_id;
          notice(output, error.message, true);
        }
      } finally {
        if (isStop) stopPending = false;
        else pending = false;
        updateButtons();
      }
    });
  }

  const cameraFrames = [...document.querySelectorAll("[data-camera]")];
  for (const box of cameraFrames) {
    const image = box.querySelector("img");
    const label = box.querySelector("span");
    let etag = "";
    let imageUrl = "";
    image.addEventListener("load", () => { image.hidden = false; label.hidden = true; });
    image.addEventListener("error", () => { image.hidden = true; label.hidden = false; });

    function clearCamera() {
      if (imageUrl) URL.revokeObjectURL(imageUrl);
      imageUrl = etag = "";
      image.removeAttribute("src");
      image.hidden = true;
      label.hidden = false;
    }

    async function refreshCamera() {
      const started = performance.now();
      const name = box.dataset.camera;
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 700);
      try {
        if (document.hidden) return;
        if (!latest.cameras?.includes(name)) {
          clearCamera();
          return;
        }
        const response = await fetch("api/admin/cameras/" + name, {
          cache: "no-store", headers: { "If-None-Match": etag }, signal: controller.signal,
        });
        if (response.status === 304) return;
        if (!response.ok) {
          clearCamera();
          return;
        }
        const next = URL.createObjectURL(await response.blob());
        const previous = imageUrl;
        imageUrl = image.src = next;
        etag = response.headers.get("ETag") || "";
        if (previous) URL.revokeObjectURL(previous);
      } catch {
        clearCamera();
      } finally {
        clearTimeout(timeout);
        setTimeout(refreshCamera, Math.max(0, 100 - (performance.now() - started)));
      }
    }

    refreshCamera();
  }
  let logKey = "";
  poll("api/admin/status", (data) => {
    latest = data;
    connection(data);
    showModel(data);
    const task = data.task;
    if (!data.webUnavailable && noticeTaskId && noticeTaskId !== task?.task_id) {
      noticeTaskId = stopTaskId = "";
      notice(output, "");
    }
    if (data.stop_requested) {
      noticeTaskId = stopTaskId = task.task_id;
      notice(output, "已请求停止控制，等待工控机确认。");
    } else if (task && stopTaskId === task.task_id && terminal.has(task.phase)) {
      stopTaskId = "";
      notice(output, task.message, task.phase === "FAILED" || task.hold_sent === false);
    }
    const bpxPick = ["bpx_pick", "bpx_delivery"].includes(task?.navigation_mode);
    const vla = task?.inference_ms || [];
    put($("#robot-mode"), data.robot?.navigation_mode === "fixed" ? "实机只读" :
      (data.robot ? (data.robot.simulation ? "模拟" : "实机") : "—"));
    put($("#nav-mode"), modes[data.robot?.navigation_mode] || "—");
    if (modeNote) {
      notice(modeNote, data.robot?.navigation_mode === "bpx_pick" ?
        "当前仅运行固定台架抓取。分段配送需结束当前单，再用工控机启动器进入「手动移动 · 分段调试」。" : "");
    }
    put($("#admin-product"), task?.product_name || "—");
    const station = task?.target || task?.station_id;
    put($("#station"), station === "fixed" ? "固定台架" : station === "shelf" ? "货架" : (stations[station] || "—"));
    put($("#phase"), phases[task?.phase] || "待机");
    put($("#admin-arm"), arms[task?.arm] || "—");
    const placing = task?.place_prompt && ["VLA_PLACE", "DONE"].includes(task.phase);
    put($("#prompt"), (placing ? task.place_prompt : task?.prompt) || "—");
    const timing = vla.length ? vla.at(-1).toFixed(0) + " / " +
      (vla.reduce((total, value) => total + value, 0) / vla.length).toFixed(0) + " ms" : "—";
    const commandCount = placing ? task.place_commands : task?.policy_commands;
    put($("#timing"), bpxPick && commandCount != null ? timing + " · 策略命令 " + commandCount : timing);
    put($("#gate-detail"), task?.wait?.label || "当前无待确认操作。");
    const robotDetail = data.robot?.detail;
    const diagnostic = robotDetail?.startsWith("BPX 只读") ? robotDetail : "";
    notice($("#phase-detail"), task?.record_error || task?.error ||
      (task?.navigation_mode === "fixed" ? task.message : diagnostic || task?.message) || robotDetail,
      Boolean(task?.error || task?.record_error));
    const key = (task?.task_id || "") + "/" + (task?.sequence ?? "");
    if (key !== logKey) {
      logKey = key;
      const events = [...(task?.events || [])].reverse();
      const logs = events.map((event) => {
        const li = document.createElement("li");
        const time = document.createElement("time");
        time.dateTime = event.at;
        time.textContent = new Date(event.at).toLocaleTimeString("zh-CN", { hour12: false });
        const text = document.createElement("span");
        text.textContent = event.message;
        li.append(time, text);
        return li;
      });
      if (!logs.length) {
        const empty = document.createElement("li");
        empty.textContent = "等待任务事件";
        logs.push(empty);
      }
      $("#logs").replaceChildren(...logs);
    }
    updateButtons();
  });
}

if (document.body.dataset.page === "admin") admin();
else customer();
