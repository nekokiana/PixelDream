"""按工程精度在 CPU 复算全部 12 步，输出图像、属性编号及潜变量。"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from compile_sb3 import compile_tables
from inspect_step import trajectory
sys.path.insert(0, str(Path(__file__).resolve().parent / 'work/avatar7'))
import atlas
import pairing
import reference


def simulate(weights, seed):
    tables = compile_tables(weights)
    model = json.loads((weights / "run.json").read_text("utf8"))
    model.update(tables)
    heads = json.loads((weights / "pairing.json").read_text("utf8"))["heads"]
    heads = [(a, b, np.array(w)) for a, b, w in heads]
    w = np.array(tables["WC"]).reshape(-1, 96)
    b = np.array(tables["BC"])
    _, canvas = reference.start(seed)
    frames = [reference.preview(canvas)]
    trace = []
    for i, (a, s, z, v, c, eps, nxt) in enumerate(trajectory(model, seed)):
        codes = pairing.select(w @ c + b, model["sizes"], heads)
        clean = atlas.render(codes[None, :])[0].astype(float) - 127.5
        canvas = tables["保留表"][i]*canvas + tables["信号表"][i]*clean
        frames.append(reference.preview(canvas) if i < 11 else
                      np.clip(np.rint(canvas + 127.5), 0, 255).astype("uint8"))
        trace.append(dict(step=i+1, alpha=a, sigma=s, z=z.tolist(), v=v.tolist(),
                          c=c.tolist(), eps=eps.tolist(), z_next=nxt.tolist(), codes=codes.tolist()))
    return frames, trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=15)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not 0 <= args.seed < 1000000:
        p.error("种子范围为 0 到 999999")
    if args.out.exists():
        p.error("--out 需要新的输出目录")
    frames, trace = simulate(args.weights, args.seed)
    args.out.mkdir(parents=True)
    for i, frame in enumerate(frames):
        Image.fromarray(frame).save(args.out / f"{i:02}.png")
    (args.out / "trace.json").write_text(json.dumps(trace, indent=1, allow_nan=False), encoding="utf8")
    print("codes", trace[-1]["codes"])
    print("RGB sha256", hashlib.sha256(frames[-1].tobytes()).hexdigest())


if __name__ == "__main__":
    main()
