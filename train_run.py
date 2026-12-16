"""在独立实验目录中运行原始训练器。相对数据路径从此脚本所在的源码根目录解析。"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TRAINER = ROOT / "work/training_v2_5"
DEFAULTS = ROOT / "configs/pixel96.json"


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULTS)
    p.add_argument("--check", action="store_true", help="检查配置并显示命令，不创建实验")
    args = p.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    fields = {"name", "dataset", "device", "epochs", "batch", "denoiser_steps", "noise_batch", "whitening"}
    if not isinstance(cfg, dict) or set(cfg) != fields:
        p.error(f"需要以下配置字段 {sorted(fields)}")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", str(cfg["name"])):
        p.error("name 应以字母或数字开头，只能含字母、数字、下划线和短横线，最多 64 位")
    dest = ROOT / "runs" / str(cfg["name"])
    if dest.exists() or dest.is_symlink():
        p.error(f"{dest} 已存在，请更改配置中的 name，避免覆盖历史训练")
    data = (ROOT / cfg["dataset"]).resolve()
    if not data.is_file():
        p.error(f"找不到 {data}，请先生成或解压数据集")
    if cfg["device"] not in ("auto", "cuda", "cpu"):
        p.error("device 只能取 auto、cuda 或 cpu")
    for key in ("batch", "noise_batch", "epochs", "denoiser_steps"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            p.error(f"{key} 必须为正整数")
    if not 2 <= cfg["batch"] <= 188416:
        p.error("batch 超出本项目的范围 2 至 188416")
    if type(cfg["whitening"]) not in (float, int) or not 0 <= cfg["whitening"] < 1:
        p.error("whitening 取值范围为 [0,1)")
    import torch
    device = cfg["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu"
    if device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        p.error("当前环境无法使用 CUDA BF16，请切换到 cpu 或检查 PyTorch 与 GPU")
    free = shutil.disk_usage(ROOT).free
    if free < data.stat().st_size + 30_000_000:
        p.error("实验目录需要一份训练数据副本和模型文件，磁盘剩余空间不足")
    cmd = [sys.executable, "-u", "train.py", "--device", device]
    for key in ("epochs", "batch", "denoiser_steps", "noise_batch", "whitening"):
        cmd += ["--" + key.replace("_", "-"), str(cfg[key])]
    print("experiment", dest)
    print("dataset", data)
    print(subprocess.list2cmdline(cmd), flush=True)
    if args.check:
        return
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "config.json").write_text(json.dumps({**cfg, "device": device}, indent=2), encoding="utf-8")
    for name in ("train.py", "pairing.py"):
        shutil.copyfile(TRAINER / name, dest / name)
    shutil.copyfile(data, dest / "trainset.npz")
    with (dest / "train.log").open("w", encoding="utf-8") as log:
        with subprocess.Popen(cmd, cwd=dest, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace") as child:
            for line in child.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            if child.wait():
                raise SystemExit(f"训练失败，请检查 {dest / 'train.log'}")
    metrics = json.loads((dest / "train_metrics.json").read_text("utf-8"))
    if metrics["sha256"] != hashlib.sha256((dest / "run.json").read_bytes()).hexdigest():
        raise SystemExit("导出权重校验失败")
    print("next:", "python", (dest / "pairing.py").relative_to(ROOT).as_posix())


if __name__ == "__main__":
    run()
