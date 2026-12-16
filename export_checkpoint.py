"""将《像素绘梦》v2.5 训练检查点导出为 1.0 发布版使用的 run.json。

只需要 CPU、PyTorch 和 NumPy。输入应来自可信的 train.py 训练过程。
检查点没有保存 DDIM 时间表，本脚本内置该版本的 12 步常量。
搭配表由 pairing.py 另行拟合，无法单凭 training.pt 重建。
"""

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import zipfile


D, H, STEPS = 96, 224, 12
SIZES = [20, 10, 16, 5, 10, 16, 18, 11, 9, 16, 32, 8, 12, 28, 20, 22, 26]

# 原训练脚本使用 angles = np.linspace(pi / 2, 0, 13)，分别求 cos 与 sin，
# 再把两端校正至精确的 0 或 1。保留发布时的 binary64 数值，避免跨平台
# 三角函数的末位差异改变 run.json 的 SHA-256。
ALPHA = (
    0.0, 0.1305261922200517, 0.25881904510252074, 0.38268343236508984,
    0.4999999999999999, 0.6087614290087207, 0.7071067811865476,
    0.7933533402912352, 0.8660254037844386, 0.9238795325112867,
    0.9659258262890682, 0.9914448613738104, 1.0,
)
SIGMA = (
    1.0, 0.9914448613738104, 0.9659258262890683, 0.9238795325112867,
    0.8660254037844387, 0.7933533402912352, 0.7071067811865476,
    0.6087614290087207, 0.5, 0.3826834323650898, 0.2588190451025209,
    0.13052619222005166, 0.0,
)
A, B = 0.9914448613738104, -0.13052619222005157  # cos(π/24), −sin(π/24)


def export_bytes(checkpoint):
    """按 Trainer.export 的字段顺序、展开顺序和小数精度生成 UTF-8 字节。"""
    import numpy as np
    import torch

    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if not isinstance(state, dict):
        raise ValueError("检查点顶层必须为参数字典")
    sizes = state["sizes"]
    if not isinstance(sizes, list) or sizes != SIZES or any(type(n) is not int for n in sizes):
        raise ValueError(f"sizes 与 1.0 模板的 17 组属性不匹配，应为 {SIZES}")
    net = state["denoiser"]
    expected = {f"{field}.{i}" for field in ("weights", "offsets") for i in range(3)}
    if not isinstance(net, dict) or set(net) != expected:
        raise ValueError("denoiser 需要且只应包含 weights.0 至 weights.2 和 offsets.0 至 offsets.2")

    def flatten(params, key, shape):
        tensor = params[key]
        if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
            raise ValueError(f"{key} 必须是浮点张量")
        if tuple(tensor.shape) != shape:
            raise ValueError(f"{key} 的形状应为 {shape}，实际为 {tuple(tensor.shape)}")
        # 按行连续存储。先转为双精度，再保留六位小数，避免引入 float32 尾差。
        values = tensor.detach().double().numpy().ravel(order="C")
        if not np.isfinite(values).all():
            raise ValueError(f"{key} 含 NaN 或无穷大")
        return np.round(values, 6).tolist()

    # decoder_W 和 decoder_b 已在训练时完成潜空间变换与校准。
    # encoder、center、scale、whiten、inverse 用于训练，不再次应用于读出层。
    data = {
        "D": D,
        "H": H,
        "sizes": sizes,
        "A": [A] * STEPS,
        "B": [B] * STEPS,
        "P": list(ALPHA[:-1]),
        "Q": [-s for s in SIGMA[:-1]],
        "alpha": list(ALPHA),
        "sigma": list(SIGMA),
        "WC": flatten(state, "decoder_W", (sum(sizes), D)),
        "BC": flatten(state, "decoder_b", (sum(sizes),)),
    }
    for i, (rows, cols) in enumerate(((H, D), (H, H), (D, H))):
        data[f"W{i+1}"] = flatten(net, f"weights.{i}", (rows, cols))
        data[f"B{i+1}"] = flatten(net, f"offsets.{i}", (STEPS, rows))
    # 末步直接得到无噪估计。训练脚本显式对齐这两个数，消除最后一位差异。
    data["P"][-1], data["Q"][-1] = A, B
    return json.dumps(data, separators=(",", ":"), allow_nan=False).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="训练生成的 training.pt")
    parser.add_argument("--out", type=Path, required=True, help="新建的 run.json 文件路径")
    args = parser.parse_args()
    out = args.out
    if out.suffix.lower() != ".json":
        parser.error("--out 应指向 .json 文件")
    if out.exists() or out.is_symlink():
        parser.error(f"拒绝覆盖已有路径 {out}，请更换 --out")
    if not args.checkpoint.is_file():
        parser.error(f"找不到检查点文件 {args.checkpoint}")
    try:
        raw = export_bytes(args.checkpoint)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("xb") as file:
            file.write(raw)
    except ImportError as exc:
        parser.error(f"请检查 PyTorch 和 NumPy 安装，{exc}")
    except KeyError as exc:
        parser.error(f"检查点缺少字段 {exc}")
    except (OSError, ValueError, TypeError, RuntimeError, EOFError,
            pickle.UnpicklingError, zipfile.BadZipFile) as exc:
        parser.error(f"导出失败，{exc}")
    print(f"已导出 {out}，共 {len(raw):,} 字节")
    print(f"SHA-256  {hashlib.sha256(raw).hexdigest()}")


if __name__ == "__main__":
    main()
