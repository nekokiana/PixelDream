"""验证梯度、部分白化、线性折叠、DDIM 及指定神经元。只依赖 NumPy。"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from inspect_step import trajectory, scratch_weights

rng = np.random.default_rng(15)


def check(name, a, b, atol=1e-10):
    error = float(np.abs(np.asarray(a)-np.asarray(b)).max())
    print(f"{name:<20} max |err| = {error:.3g}")
    if not np.isfinite(error) or error > atol:
        raise ValueError(name)


def identities():
    scores = rng.normal(size=16)
    truth = 5
    def loss(x):
        return np.logaddexp.reduce(x)-x[truth]
    step = 1e-5
    numeric = np.array([(loss(scores+step*u)-loss(scores-step*u))/(2*step) for u in np.eye(16)])
    grad = np.exp(scores-np.logaddexp.reduce(scores))
    grad[truth] -= 1
    check("CE gradient", numeric, grad, 1e-8)
    # 以下小矩阵仅作等式测试，和真实 96 维速度轨迹分开验证。
    h = rng.normal(size=(512, 8))
    h[:, 1] += 1.5*h[:, 0]
    mu = h.mean(0)
    sd = h.std(0, ddof=1).clip(0.001)
    r = (h-mu)/sd
    values, axes = np.linalg.eigh(r.T@r/(len(r)-1))
    f = np.sqrt(.5+.5*values)
    rho = math.sqrt(np.mean(values/f**2))
    transform = ((axes/f)@axes.T)/rho
    inverse = ((axes*f)@axes.T)*rho
    x = r@transform
    check("average variance", x.var(axis=0, ddof=1).mean(), 1)
    w = rng.normal(size=(17,8))
    b = rng.normal(size=17)
    wc = (w*sd)@inverse
    bc = w@mu+b
    check("readout fold", h@w.T+b, x@wc.T+bc)
    d = math.pi/24
    theta = np.arange(12, 0, -1)[:, None]*d
    a,s = np.cos(theta),np.sin(theta)
    an,sn = np.cos(theta-d),np.sin(theta-d)
    x,e = rng.normal(size=(2,12,96))
    z = a*x+s*e
    v = a*e-s*x
    check("clean", a*z-s*v, x)
    check("noise", s*z+a*v, e)
    check("rotation", z*z+v*v, x*x+e*e)
    check("DDIM", np.cos(d)*z-np.sin(d)*v, an*x+sn*e)
    y,U = rng.normal(size=(2,12,64))
    check("RGB recurrence", (sn/s)*y+(an-a*sn/s)*U, an*U+sn*(y-a*U)/s)


def actual(path):
    net = scratch_weights(json.loads((path / "run.json").read_text("utf-8")))
    rows = list(trajectory(net, 15))
    a,s,z,v,c,e,nxt = rows[6]
    w = np.array(net["W1"][96:192])
    b = net["B1"][1345]
    print("step 7, neuron 2: bias, term 1, sum 1..8, dot, ReLU")
    print(*(f"{q:.8f}" for q in (b, w[0]*z[0], w[:8]@z[:8], w@z, max(0,w@z+b))))
    print("step 7, dim 1: z, v, clean, noise, z_next")
    print(*(f"{q[0]:.8f}" for q in (z,v,c,e,nxt)))
    check("step 7 -> 8", nxt, rows[7][2])
    check("step 12", rows[-1][4], rows[-1][6])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=Path(__file__).resolve().parent/"work/avatar7")
    args = p.parse_args()
    identities()
    actual(args.weights)
