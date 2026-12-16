"""Offline trainer for the 64-square Scratch project.

Inputs: trainset.npz with uint8 RGB images x, zero-based categorical rendering
codes y and the number of possible values for each code in sizes. Training uses
only these images and labels. The packed SB3 needs neither PyTorch nor NumPy.

The convolutional encoder fuses 16x16 and 8x8 features in a compact code.
Training gives extra weight to small facial and hair features. A velocity
model learns a 12-step deterministic DDIM sampler with zero terminal SNR.
Joint-frequency calibration is folded into the deployed linear readout.
RGB images and labels live in ordinary host RAM. Only a pair of reusable
pinned batch buffers and the current network inputs cross the CUDA boundary.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parent
D, H, STEPS = 96, 224, 12
SEED = 20261218
DELTA = math.pi / (2 * STEPS)
angles = np.linspace(math.pi / 2, 0.0, STEPS + 1)
ALPHA, SIGMA = np.cos(angles), np.sin(angles)
ALPHA[0] = SIGMA[-1] = 0.0
ALPHA[-1] = SIGMA[0] = 1.0

# In atlas.sample order. Vocabulary widths are loaded from the dataset.
ATTRIBUTES = (
    "hair_color",
    "eye_color",
    "background",
    "skin",
    "outfit_color",
    "pattern",
    "back_hair",
    "outfit",
    "jaw",
    "mouth",
    "eyes",
    "brows",
    "side_locks",
    "fringe",
    "headwear",
    "accessory",
    "pose",
)
GROUP_WEIGHTS = (
    1.0,
    1.20,
    0.90,
    1.0,
    1.0,
    0.90,
    1.20,
    1.0,
    1.20,
    1.60,
    1.65,
    1.65,
    1.35,
    1.35,
    1.20,
    1.15,
    1.25,
)
FACIAL = (9, 10, 11)
HAIR = (6, 12, 13)
HEAD_POSE = (6, 13, 14, 16)
# Allocate weight per family so adding hair pairs does not dilute expression.
FAMILIES = {
    "expression": (0.42, ((9, 10), (10, 11), (9, 11))),
    "hair": (0.23, ((6, 13), (12, 13), (6, 12), (8, 13))),
    "styling": (0.15, ((14, 15), (13, 15), (13, 14), (6, 14), (10, 15))),
    "pose": (0.20, ((14, 16), (15, 16), (6, 16), (13, 16), (8, 16))),
}
PAIRS = tuple(pair for _, pairs in FAMILIES.values() for pair in pairs)


class HostBatches:
    """Gather CPU rows without copying or page-locking the full RGB array.

    Each event marks completion of the previous host-to-device transfers
    from its slot. CPU writes to that slot wait only for those copies, not
    for the subsequent forward/backward passes. No worker processes or
    replicated dataset on Windows.
    """

    def __init__(self, x, y, batch_size, device):
        self.x = torch.from_numpy(x)
        self.y = torch.as_tensor(y, dtype=torch.long, device="cpu")
        self.device = torch.device(device)
        self.slot = 0
        self.buffers = []
        self.recorded = [False, False]
        if self.device.type == "cuda":
            for _ in range(2):
                images = torch.empty((batch_size, *self.x.shape[1:]), dtype=torch.uint8, pin_memory=True)
                labels = torch.empty((batch_size, self.y.shape[1]), dtype=torch.long, pin_memory=True)
                self.buffers.append((images, labels, torch.cuda.Event()))

    def fetch(self, ids, targets=True):
        if not self.buffers:
            return self.x.index_select(0, ids), self.y.index_select(0, ids) if targets else None
        slot = self.slot
        images, labels, copied = self.buffers[slot]
        self.slot = 1 - self.slot
        if self.recorded[slot]:
            copied.synchronize()
        count = len(ids)
        assert count <= len(images)
        cpu_images = images[:count]
        torch.index_select(self.x, 0, ids, out=cpu_images)
        if targets:
            cpu_labels = labels[:count]
            torch.index_select(self.y, 0, ids, out=cpu_labels)
        x = cpu_images.to(self.device, non_blocking=True)
        y = cpu_labels.to(self.device, non_blocking=True) if targets else None
        copied.record(torch.cuda.current_stream(self.device))
        self.recorded[slot] = True
        return x, y


def block(c_in, c_out, stride=1):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 4 if stride == 2 else 3, stride, 1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.SiLU(inplace=True),
    )


def joint_frequencies(labels, sizes):
    """Empirical probabilities for selected pairs, including unseen cells."""
    tables = {}
    for i, j in PAIRS:
        n, m = sizes[i], sizes[j]
        flat = labels[:, i] * m + labels[:, j]
        tables[i, j] = np.bincount(flat, minlength=n * m).reshape(n, m) / len(labels)
    return tables


def joint_distance(reference, actual):
    return {
        f"{ATTRIBUTES[i]}__{ATTRIBUTES[j]}": float(np.abs(reference[i, j] - actual[i, j]).sum() / 2)
        for i, j in PAIRS
    }


def family_distances(distances):
    return {
        name: float(np.mean([distances[f"{ATTRIBUTES[i]}__{ATTRIBUTES[j]}"] for i, j in pairs]))
        for name, (_, pairs) in FAMILIES.items()
    }


class FeatureEncoder(nn.Module):
    """Keep a spatial bypass for small details before halving resolution."""

    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(
            block(3, 32, 2),
            block(32, 32),
            block(32, 48, 2),
            block(48, 64),
        )
        self.detail = nn.Sequential(
            nn.Conv2d(64, 4, 1, bias=False),
            nn.BatchNorm2d(4),
            nn.Flatten(),
            nn.Linear(16 * 16 * 4, D, bias=False),
        )
        self.context = nn.Sequential(
            block(64, 80, 2),
            block(80, 96),
            nn.Conv2d(96, 8, 3, 1, 1, bias=False),
            nn.BatchNorm2d(8),
            nn.Flatten(),
            nn.Linear(8 * 8 * 8, D, bias=False),
        )
        self.normalize = nn.BatchNorm1d(D, affine=False)

    def forward(self, x):
        features = self.trunk(x)
        return self.normalize(self.context(features) + 0.5 * self.detail(features))


class Encoder(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.encode = FeatureEncoder()
        self.readout = nn.Linear(D, classes)

    def forward(self, x):
        return self.readout(self.encode(x))


class Velocity(nn.Module):
    """One time-indexed additive bias for every affine transform."""

    def __init__(self, width, steps, layers):
        super().__init__()
        dims = [D] + [width] * layers + [D]
        self.weights = nn.ParameterList()
        self.offsets = nn.ParameterList()
        for prev, size in itertools.pairwise(dims):
            self.weights.append(nn.Parameter(nn.Linear(prev, size, bias=False).weight.detach()))
            self.offsets.append(nn.Parameter(torch.randn(steps, size) * 0.05))

    def forward(self, z, t):
        for i, (w, b) in enumerate(zip(self.weights, self.offsets)):
            z = F.linear(z, w) + b[t]
            if i != len(self.weights) - 1:
                z = F.relu(z)
        return z


class Trainer:
    def __init__(self, x, y, sizes, args):
        self.start = time.perf_counter()
        self.device = args.device
        self.cuda = str(self.device).startswith("cuda")
        self.args = args
        assert x.dtype == np.uint8 and x.shape[1:] == (64, 64, 3)
        assert y.shape == (len(x), len(sizes)) and (y >= 0).all() and (y < sizes).all()
        assert len(x) >= 256
        self.sizes = sizes.astype(int).tolist()
        assert len(self.sizes) == len(ATTRIBUTES) == len(GROUP_WEIGHTS)
        self.loss_weights = torch.tensor(GROUP_WEIGHTS, device=self.device)
        self.loss_weights /= self.loss_weights.mean()
        self.data = HostBatches(x, y, args.batch, self.device)
        ids = torch.randperm(len(x), device="cpu")
        nv = min(8192, max(128, len(x) // 20))
        self.val, self.train = ids[:nv], ids[nv:]
        self.val_targets = self.data.y.index_select(0, self.val).to(self.device)
        indices = np.full((len(sizes), max(self.sizes)), sum(self.sizes))
        k = 0
        for g, n in enumerate(self.sizes):
            indices[g, :n] = np.arange(k, k + n)
            k += n
        self.lookup = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        self.net = Encoder(k).to(device=self.device, memory_format=torch.channels_last)
        self.summary = {
            "seed": SEED,
            "train": len(self.train),
            "validation": nv,
            "sizes": self.sizes,
            "attributes": list(ATTRIBUTES),
            "loss_weights": self.loss_weights.tolist(),
            "encoder_features": [[16, 16, 4], [8, 8, 8]],
            "batch_size": args.batch,
            "epochs": args.epochs,
            "noise_batch_size": args.noise_batch,
            "host_rgb_bytes": int(x.nbytes),
            "pinned_batch_slots": len(self.data.buffers),
        }

    def time(self):
        return round(time.perf_counter() - self.start, 2)

    @staticmethod
    def normalize(images):
        return images.float().permute(0, 3, 1, 2).mul_(1 / 127.5).sub_(1)

    def unpack(self, logits):
        return F.pad(logits.float(), (0, 1), value=-1.0e5)[:, self.lookup]

    def losses(self, logits, y):
        return F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view_as(y)

    @torch.no_grad()
    def codes(self, ids):
        self.net.eval()
        encoded = torch.empty((len(ids), D), device=self.device)
        for i, sel in enumerate(ids.split(self.args.batch)):
            image, _ = self.data.fetch(sel, targets=False)
            start = i * self.args.batch
            encoded[start : start + len(sel)] = self.net.encode(self.normalize(image))
        return encoded

    def fit_encoder(self):
        batch = self.args.batch
        epochs = self.args.epochs
        assert len(self.train) >= batch
        opt = torch.optim.AdamW(self.net.parameters(), weight_decay=0.01, fused=self.cuda)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            max_lr=0.0035,
            epochs=epochs,
            steps_per_epoch=len(self.train) // batch,
            pct_start=0.13,
            div_factor=7,
            final_div_factor=8,
            cycle_momentum=False,
        )
        best = math.inf
        for e in range(epochs):
            self.net.train()
            ids = self.train[torch.randperm(len(self.train), device="cpu")]
            running = torch.zeros((), device=self.device)
            for sel in ids[: len(ids) // batch * batch].split(batch):
                opt.zero_grad(set_to_none=True)
                images, labels = self.data.fetch(sel)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.cuda):
                    out = self.net(self.normalize(images))
                loss = (self.losses(self.unpack(out), labels) * self.loss_weights).mean()
                running.add_(loss.detach())
                loss.backward()
                opt.step()
                schedule.step()
            with torch.no_grad():
                pred = self.unpack(self.net.readout(self.codes(self.val)))
                group_ce = self.losses(pred, self.val_targets).mean(0)
                val_loss = (group_ce * self.loss_weights).mean().item()
                hits = pred.argmax(-1) == self.val_targets
                acc = hits.float().mean(0)
                expression = hits[:, FACIAL].all(1).float().mean().item()
                hair = hits[:, HAIR].all(1).float().mean().item()
                head_pose = hits[:, HEAD_POSE].all(1).float().mean().item()
                print(
                    f"{self.time():6}  encoder {e + 1:2}  train={running.item() / (len(ids) // batch):.4f}"
                    f" weighted val={val_loss:.4f}  code hit rate={acc.mean().item():.4f}"
                    f"  expression={expression:.4f}  hair={hair:.4f}  head/pose={head_pose:.4f}",
                    flush=True,
                )
                if val_loss < best:
                    best = val_loss
                    self.best = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
                    self.summary.update(
                        epoch=e + 1,
                        ce=group_ce.mean().item(),
                        weighted_ce=best,
                        ce_by_group=group_ce.tolist(),
                        hit_rate=acc.tolist(),
                        expression_exact=expression,
                        hair_exact=hair,
                        head_pose_exact=head_pose,
                    )
        self.net.load_state_dict(self.best)
        self.net.eval()
        with torch.no_grad():
            code = self.codes(self.train)
            self.mu = code.mean(0)
            self.sd = code.std(0).clamp_min(0.001)
            self.standard = ((code - self.mu) / self.sd).contiguous()
            print(
                "held-out accuracy by code", [round(x, 3) for x in self.summary["hit_rate"]], flush=True
            )

    @torch.no_grad()
    def prepare_latent(self, strength):
        # Shrink the empirical covariance towards I. Partial whitening limits
        # elongated latent directions while retaining valid style correlations.
        raw = self.standard
        cov = torch.zeros((D, D), dtype=torch.float64, device=self.device)
        for portion in raw.split(8192):
            rows = portion.double()
            cov.addmm_(rows.T, rows)
        cov /= len(raw) - 1
        values, axes = torch.linalg.eigh(cov.cpu())
        factor = ((1 - strength) + strength * values).clamp_min(1.0e-4).sqrt()
        white = (axes / factor) @ axes.T
        inverse = (axes * factor) @ axes.T
        scale = ((values / factor.square()).mean().clamp_min(1.0e-4)).sqrt()
        self.white = (white / scale).to(raw)
        self.inverse = (inverse * scale).to(raw)
        self.z = (raw @ self.white).contiguous()
        self.cw = (self.net.readout.weight * self.sd) @ self.inverse
        self.cb = self.net.readout.bias + self.net.readout.weight @ self.mu
        self.summary["whitening_strength"] = strength

    def train_velocity(self, iterations):
        n = STEPS
        a = torch.as_tensor(ALPHA[:-1], dtype=torch.float32, device=self.device)[:, None]
        b = torch.as_tensor(SIGMA[:-1], dtype=torch.float32, device=self.device)[:, None]
        net = Velocity(H, n, 2)
        net.to(self.device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.003, fused=self.cuda)
        lr = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            max_lr=0.003,
            total_steps=iterations,
            pct_start=0.08,
            cycle_momentum=False,
            div_factor=4,
            final_div_factor=5,
        )
        batch = self.args.noise_batch
        stats = torch.zeros(2, device=self.device)
        for it in range(1, iterations + 1):
            with torch.no_grad():
                z = self.z[torch.randint(len(self.z), (batch,), device=self.device)]
                t = torch.randint(n, (batch,), device=self.device)
                e = torch.randn_like(z)
                at, bt = a[t], b[t]
                xt = at * z + bt * e
                target = at * e - bt * z
            opt.zero_grad(set_to_none=True)
            out = net(xt, t)
            loss = F.mse_loss(out, target)
            loss.backward()
            opt.step()
            lr.step()
            with torch.no_grad():
                stats[0].add_(loss)
                stats[1].add_(1)
            if it % 1500 == 0 or it == iterations:
                ma, steps = stats.tolist()
                print(f"{self.time():6}  denoiser {it:5}  mse={ma / steps:.5f}", flush=True)
                self.summary["denoiser"] = {
                    "iterations": it,
                    "mse": ma / steps,
                    "steps": n,
                    "hidden": H,
                    "latent": D,
                }
                stats.zero_()
        net.requires_grad_(False)
        return net.eval()

    @torch.no_grad()
    def sample(self, count, trace=None):
        z = torch.randn(count, D, device=self.device)
        for step in range(STEPS):
            r = self.denoiser(z, step)
            if trace is not None:
                estimate = ALPHA[step] * z - SIGMA[step] * r
                trace.append(self.unpack(F.linear(estimate, self.cw, self.cb)).argmax(-1))
            z = math.cos(DELTA) * z - math.sin(DELTA) * r
        return z

    @torch.no_grad()
    def evaluate_velocity(self):
        """Evaluate all denoising times on RGB images held out from training.

        At t=0 there is no signal, so the minimum unconditional mean square
        velocity predictor is zero. On later steps the network can exploit
        non-Gaussian structure. The baseline reuses the same samples and noise.
        """
        clean = ((self.codes(self.val) - self.mu) / self.sd) @ self.white
        noise = torch.randn_like(clean)
        mse = []
        baseline = []
        for t in range(STEPS):
            a, s = ALPHA[t], SIGMA[t]
            x = a * clean + s * noise
            v = a * noise - s * clean
            mse.append(F.mse_loss(self.denoiser(x, t), v).item())
            baseline.append(v.square().mean().item())
        self.summary.update(val_velocity_mse=mse, val_zero_velocity_mse=baseline)
        print(
            "validation v-MSE",
            round(float(np.mean(mse)), 4),
            "zero-predictor",
            round(float(np.mean(baseline)), 4),
            flush=True,
        )

    @torch.no_grad()
    def fit_offsets(self, scores, gt):
        """Match training-set marginals by adjusting only class intercepts."""
        adjustments = []
        for i, group in enumerate(scores.split(self.sizes, 1)):
            n = self.sizes[i]
            hist = torch.as_tensor(
                np.bincount(gt[:, i], minlength=n) / len(gt), dtype=torch.float32, device=self.device
            )
            scale = group.std(0).mean().clamp_min(0.25)
            b = torch.zeros(n, device=self.device)
            # Stop at the finite calibration resolution when categories are tied.
            for j in range(80):
                selected = (group + b).argmax(1, keepdim=True)
                freq = torch.zeros_like(group).scatter_(1, selected, 1.0).mean(0)
                b += (
                    scale * ((hist - freq) / (hist + 0.045)).clamp(-0.9, 0.9) * (0.5 if j < 45 else 0.13)
                )
            adjustments.append(b)
        return torch.cat(adjustments)

    @torch.no_grad()
    def joint_update(self, reference, actual, scores):
        """Fit a small score-mixing correction from pair co-occurrence errors.

        An underrepresented pair (e.g. eyes and a matching mouth) gives its
        classes a little of each other's centered linear scores. Bound each
        row correction relative to its original norm. Never hard-code which
        combinations are allowed. The adjustments are folded into WC.
        """
        groups = self.cw.split(self.sizes, 0)
        scale = [v.std(0).mean().clamp_min(0.25) for v in scores.split(self.sizes, 1)]
        basis = [(w - w.mean(0)) / s for w, s in zip(groups, scale)]
        changes = [torch.zeros_like(w) for w in groups]
        # Discard marginal errors already handled by fit_offsets, and shrink
        # noisy residuals for rare combinations with few expected samples.
        for i, j in PAIRS:
            target, seen = reference[i, j], actual[i, j]
            independent = np.outer(target.sum(axis=1), target.sum(axis=0))
            baseline = np.outer(seen.sum(axis=1), seen.sum(axis=0))
            residual = ((target - independent) - (seen - baseline)) / np.sqrt(
                independent.clip(min=1.0e-5)
            )
            expected = independent * len(scores)
            residual *= expected / (expected + 5)
            if (i, j) in FAMILIES["expression"][1]:
                residual *= 1.20
            delta = torch.as_tensor(residual, device=self.device, dtype=self.cw.dtype)
            changes[i] += scale[i] * (delta @ basis[j])
            changes[j] += scale[j] * (delta.T @ basis[i])
        update = torch.cat(changes)
        norm = self.cw.norm(dim=1, keepdim=True)
        ratio = 0.30 * norm / update.norm(dim=1, keepdim=True).clamp_min(1.0e-8)
        return update * ratio.clamp_max(1.0)

    @torch.no_grad()
    def calibrate(self):
        # Derive the correction on one noise sample, choose its strength on
        # independent draws, report final statistics on a third fixed set.
        gt = self.data.y.index_select(0, self.train).numpy()
        reference = joint_frequencies(gt, self.sizes)
        fit = self.sample(24576)
        select = self.sample(12288)
        raw = F.linear(fit, self.cw, self.cb)
        base_w, base_b = self.cw, self.cb + self.fit_offsets(raw, gt)

        def predict(z, w, b):
            # Bound temporary padded logits even when one vocabulary is much
            # longer than the others. The exported decoder remains dense.
            classes = [self.unpack(F.linear(part, w, b)).argmax(-1) for part in z.split(4096)]
            return torch.cat(classes).cpu().numpy()

        initial = joint_frequencies(predict(fit, base_w, base_b), self.sizes)
        update = self.joint_update(reference, initial, raw)
        best = math.inf
        choices = []
        for strength in (0.0, 0.5, 0.85, 1.10, 1.40):
            w = base_w + strength * update
            b = base_b if not strength else base_b + self.fit_offsets(F.linear(fit, w, base_b), gt)
            observed = joint_frequencies(predict(select, w, b), self.sizes)
            distances = joint_distance(reference, observed)
            families = family_distances(distances)
            score = sum(FAMILIES[name][0] * gap for name, gap in families.items())
            choices.append(
                {
                    "strength": strength,
                    "mean_tv": float(np.mean(list(distances.values()))),
                    "family_tv": families,
                    "weighted_tv": score,
                }
            )
            if score < best:
                best = score
                self.cw, self.cb = w, b
                self.summary["joint_strength"] = strength
        self.summary["joint_calibration"] = choices
        trace = []
        unseen = self.sample(4096, trace)
        pred = predict(unseen, self.cw, self.cb)
        previous = predict(unseen, base_w, base_b)
        before = joint_distance(reference, joint_frequencies(previous, self.sizes))
        after = joint_distance(reference, joint_frequencies(pred, self.sizes))
        self.summary.update(
            joint_tv_before=before,
            joint_tv_after=after,
            family_tv_before=family_distances(before),
            family_tv_after=family_distances(after),
            calibration_weights={name: config[0] for name, config in FAMILIES.items()},
            calibration_fit_count=len(fit),
            calibration_selection_count=len(select),
        )
        print(
            "Family TV",
            self.summary["family_tv_before"],
            "->",
            self.summary["family_tv_after"],
            flush=True,
        )
        print(
            "paired attributes: strength",
            self.summary["joint_strength"],
            "independent mean TV",
            round(float(np.mean(list(before.values()))), 5),
            "->",
            round(float(np.mean(list(after.values()))), 5),
            flush=True,
        )
        labels = torch.stack(trace).cpu().numpy()
        assert np.array_equal(labels[-1], pred)
        self.summary["matched_by_step"] = np.mean(labels == pred, axis=(1, 2)).tolist()
        self.summary["composition_by_step"] = np.mean(labels[:, :, -1] == pred[:, -1], axis=1).tolist()
        self.summary["stable_by_step"] = np.mean(labels[1:] == labels[:-1], axis=(1, 2)).tolist()
        print("latent code matches final", np.round(self.summary["matched_by_step"], 3))
        print("composition matches final", np.round(self.summary["composition_by_step"], 3))
        print("latent code matches previous", np.round(self.summary["stable_by_step"], 3))
        observed = [np.bincount(pred[:, i], minlength=n).tolist() for i, n in enumerate(self.sizes)]
        target = [np.bincount(gt[:, i], minlength=n).tolist() for i, n in enumerate(self.sizes)]
        self.summary["generated_codes"] = observed
        self.summary["train_codes"] = target
        self.summary["generated_distinct"] = len(np.unique(pred, axis=0))
        self.summary["distinct_foregrounds_no_color_or_pose"] = len(np.unique(pred[:, 6:-1], axis=0))
        self.summary["covered_options"] = sum(int(np.count_nonzero(v)) for v in observed)
        self.summary["total_options"] = sum(self.sizes)
        self.summary["generated_count"] = len(pred)
        self.summary["generated_rms"] = unseen.square().mean().sqrt().item()
        tv = [
            float(np.abs(np.asarray(a) / len(pred) - np.asarray(b) / len(gt)).sum() / 2)
            for a, b in zip(observed, target)
        ]
        self.summary["marginal_tv"] = tv
        print("marginal total variation", np.round(tv, 3))
        print(
            "distinct render codes",
            self.summary["generated_distinct"],
            "/",
            len(pred),
            "rms",
            round(self.summary["generated_rms"], 3),
        )
        print(
            "distinct foregrounds without palette, background or pose",
            self.summary["distinct_foregrounds_no_color_or_pose"],
            "option coverage",
            self.summary["covered_options"],
            "/",
            sum(self.sizes),
            flush=True,
        )

    def export(self):
        def flatten(t):
            return np.round(t.detach().cpu().numpy().astype(np.float64).ravel(), 6).tolist()

        data = {
            "D": D,
            "H": H,
            "sizes": self.sizes,
            "A": [math.cos(DELTA)] * STEPS,
            "B": [-math.sin(DELTA)] * STEPS,
            "P": ALPHA[:-1].tolist(),
            "Q": (-SIGMA[:-1]).tolist(),
            "alpha": ALPHA.tolist(),
            "sigma": SIGMA.tolist(),
            "WC": flatten(self.cw),
            "BC": flatten(self.cb),
        }
        for i, (w, b) in enumerate(zip(self.denoiser.weights, self.denoiser.offsets), 1):
            data["W" + str(i)] = flatten(w)
            data["B" + str(i)] = flatten(b)
        data["P"][-1] = data["A"][-1]
        data["Q"][-1] = data["B"][-1]
        rt = ROOT / "run.json"
        weights = ROOT / "training.pt"
        torch.save(
            {
                "encoder": self.net.state_dict(),
                "center": self.mu,
                "scale": self.sd,
                "whiten": self.white,
                "inverse": self.inverse,
                "denoiser": self.denoiser.state_dict(),
                "decoder_W": self.cw,
                "decoder_b": self.cb,
                "sizes": self.sizes,
            },
            weights,
        )
        rt.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf8")
        with (ROOT / "trainset.npz").open("rb") as data:
            ds_hash = hashlib.file_digest(data, "sha256").hexdigest()
        self.summary.update(
            sha256=hashlib.sha256(rt.read_bytes()).hexdigest(),
            dataset_sha256=ds_hash,
            seconds=self.time(),
            pytorch=str(torch.__version__),
            cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(self.device) if self.cuda else "cpu",
            peak_allocated_mib=round(torch.cuda.max_memory_allocated(self.device) / 2**20, 1)
            if self.cuda
            else 0,
            peak_reserved_mib=round(torch.cuda.max_memory_reserved(self.device) / 2**20, 1)
            if self.cuda
            else 0,
        )
        (ROOT / "train_metrics.json").write_text(json.dumps(self.summary, indent=2), encoding="utf8")
        print("saved", rt, "in", self.time(), "s", flush=True)

    def run(self):
        self.fit_encoder()
        self.prepare_latent(self.args.whitening)
        del self.standard
        self.denoiser = self.train_velocity(self.args.denoiser_steps)
        del self.z
        self.calibrate()
        self.evaluate_velocity()
        if not self.args.smoke:
            self.export()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--denoiser-steps", type=int, default=20000)
    p.add_argument("--whitening", type=float, default=0.5, help="Partial whitening factor in [0,1).")
    p.add_argument("--noise-batch", type=int, default=1536)
    p.add_argument(
        "--smoke", action="store_true", help="Use small synthetic test data; write no outputs."
    )
    args = p.parse_args()
    if not 0 <= args.whitening < 1:
        p.error("--whitening must be in [0,1)")
    torch.set_num_threads(6)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    if args.smoke:
        rng = np.random.default_rng(SEED)
        sizes = rng.integers(3, 10, len(ATTRIBUTES))
        y = rng.integers(0, sizes, size=(4096, len(sizes)))
        x = np.repeat(np.repeat(y[:, :16].reshape(-1, 4, 4, 1), 16, axis=1), 16, axis=2)
        x[:, :8, :8, 0] = y[:, -1, None, None]
        x = np.repeat(x * 30, 3, axis=3).astype(np.uint8)
        args.epochs, args.denoiser_steps = 3, 150
    else:
        with np.load(ROOT / "trainset.npz", allow_pickle=False) as data:
            x, y, sizes = data["x"], data["y"], data["sizes"]
    print("running on", args.device, tuple(x.shape), "groups", sizes.tolist(), flush=True)
    Trainer(x, y, sizes, args).run()


if __name__ == "__main__":
    main()
