"""复算《像素绘梦》的潜空间轨迹。仅依赖 Python 标准库与 NumPy。

python inspect_step.py --weights . --seed 15 --dim 1
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def initial_noise(seed, dim):
    # 从种子加一开始。每两个均匀数经 Box–Muller 变成一对高斯数。
    state = seed + 1

    def uniform():
        nonlocal state
        state = (48271 * state) % 2147483647
        return state / 2147483647

    z = np.empty(dim)
    for i in range(dim):
        total = 0.0
        for _ in range(64):
            radius = math.sqrt(-2 * math.log(uniform()))
            angle = math.tau * uniform()
            # 与 Scratch 的三角函数一致，先保留十位小数。
            total += (radius * round(math.cos(angle), 10)
                      + radius * round(math.sin(angle), 10))
        z[i] = total / math.sqrt(128)
    return z


def scratch_weights(net):
    # SB3 打包时，所有网络参数和采样系数都写成八位有效数字。
    keys = ("W1", "B1", "W2", "B2", "W3", "B3", "A", "B", "P", "Q")
    return {**net, **{k: [float(f"{x:.8g}") for x in net[k]] for k in keys}}


def trajectory(net, seed):
    steps = len(net["A"])
    z = initial_noise(seed, net["D"])
    layers = []
    for k in ("1", "2", "3"):
        # 权重按行展开，偏置按步数分组。
        bias = np.asarray(net["B" + k]).reshape(steps, -1)
        weights = np.asarray(net["W" + k]).reshape(bias.shape[1], -1)
        layers.append((weights, bias))

    for t in range(steps):
        # 前两层经过 ReLU，最后一层输出带正负号的速度。
        v = z
        for i, (weights, bias) in enumerate(layers):
            v = weights @ v + bias[t]
            if i < 2:
                v = np.maximum(0, v)
        alpha, sigma = net["P"][t], -net["Q"][t]
        clean = alpha * z - sigma * v
        noise = sigma * z + alpha * v
        z_next = net["A"][t] * z + net["B"][t] * v
        yield alpha, sigma, z, v, clean, noise, z_next
        z = z_next


def main():
    parser = argparse.ArgumentParser(description="按维度查看 DDIM 采样的每一步")
    parser.add_argument("--weights", type=Path, required=True, help="包含 run.json 的目录")
    parser.add_argument("--seed", type=int, default=15, help="种子，默认 15")
    parser.add_argument("--dim", type=int, default=1, help="维度从 1 开始，默认 1")
    parser.add_argument("--full-precision", action="store_true",
                        help="直接使用 run.json 的精度，默认使用 SB3 的精度")
    args = parser.parse_args()
    if not 0 <= args.seed <= 999999:
        parser.error("种子应为 0 到 999999 之间的整数")
    try:
        net = json.loads((args.weights / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not 1 <= args.dim <= net["D"]:
        parser.error(f"维度应为 1 到 {net['D']} 之间的整数")
    if not args.full_precision:
        net = scratch_weights(net)

    k = args.dim - 1
    print(f"seed={args.seed}  dim={args.dim}")
    print("step   deg       alpha       sigma           z           v"
          "       clean       noise      z_next    rms_next")
    for step, row in enumerate(trajectory(net, args.seed), 1):
        a, s, z, v, clean, noise, nxt = row
        deg = math.degrees(math.atan2(s, a))
        rms = np.sqrt(np.mean(nxt ** 2))  # 更新后的全部维度
        values = (a, s, z[k], v[k], clean[k], noise[k], nxt[k], rms)
        print(f"{step:4} {deg:5.1f}" + "".join(f"{x:12.8f}" for x in values))


if __name__ == "__main__":
    main()
