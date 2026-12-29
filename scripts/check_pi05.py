"""One local BPX inference in the existing OpenPI environment. No socket or robot client."""

import argparse
import json
import os
import sys
from pathlib import Path
from time import monotonic


ROOT = Path(__file__).resolve().parents[1]


def run(checkpoint, config_name, prompt):
    import numpy as np
    from openpi.policies import bpx_constants, policy_config
    from openpi.training import config

    train = config.get_config(config_name)
    print(f"Loading {config_name} from {checkpoint}", flush=True)
    policy = policy_config.create_trained_policy(train, checkpoint)
    observation = {
        "images": {key: np.zeros(bpx_constants.BPX_SOURCE_IMAGE_SHAPE, dtype=np.uint8)
                   for key in bpx_constants.BPX_IMAGE_KEYS},
        "qpos": np.zeros(bpx_constants.BPX_RAW_DIM, dtype=np.float32),
        "prompt": prompt,
    }
    started = monotonic()
    actions = np.asarray(policy.infer(observation)["actions"])
    if actions.shape != (30, 23) or actions.dtype.kind != "f" or not np.isfinite(actions).all():
        raise ValueError(f"模型须返回有限浮点动作 (30, 23)，收到 {actions.shape} {actions.dtype}")
    return {"checkpoint": str(checkpoint), "policy_config": config_name,
            "input": "synthetic", "prompt": prompt, "action_shape": list(actions.shape),
            "first_inference_s": round(monotonic() - started, 3), "motion_commands_sent": 0}


def main():
    parser = argparse.ArgumentParser(description="BPX π0.5 本地单次前向检查，不连接机器人")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--openpi-root", type=Path, default=Path.home() / "zzk_data/openpi-bpx-pi05-finetune")
    parser.add_argument("--policy-config", help="默认从 checkpoint 的 <配置>/<实验>/<步数> 路径读取")
    args = parser.parse_args()
    checkpoint = args.checkpoint.expanduser().absolute()
    root = args.openpi_root.expanduser().resolve()
    if not checkpoint.is_dir():
        parser.error(f"checkpoint 目录不存在：{checkpoint}")
    if not (root / "src/openpi/policies/bpx_constants.py").is_file():
        parser.error("未找到一代 BPX OpenPI 源码，请用 --openpi-root 指定已有工程目录")
    python = root / ".venv/bin/python"
    if not python.is_file():
        parser.error(f"未找到已有 OpenPI 环境：{python}")
    if Path(sys.prefix).resolve() != python.parent.parent.resolve():
        if os.environ.get("RETAIL_PI05_RETRY"):
            parser.error("无法进入指定的 OpenPI 环境")
        os.environ["RETAIL_PI05_RETRY"] = "1"
        os.execv(str(python), [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])
    config_name = args.policy_config or checkpoint.parent.parent.name
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2,3")
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")
    catalog = json.loads((ROOT / "products.json").read_text(encoding="utf-8"))
    prompt = next(item["prompts"]["left"] for item in catalog if item["product_id"] == "chips_blue")
    sys.path.insert(0, str(root / "src"))
    os.chdir(root)
    print(json.dumps(run(checkpoint, config_name, prompt), indent=2))


if __name__ == "__main__":
    main()
