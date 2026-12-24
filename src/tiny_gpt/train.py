"""Train the GPT. Safe to stop: running it again continues from the last checkpoint."""

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from .config import ARTIFACTS, CHECKPOINT, REPORTS, load_config
from .data import get_batch, load_tokens
from .model import GPT, ModelConfig


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def learning_rate(step: int, cfg: dict) -> float:
    """Rise linearly during warmup, then fall along half a cosine wave."""
    if step < cfg["warmup_steps"]:
        return cfg["learning_rate"] * (step + 1) / cfg["warmup_steps"]
    done = (step - cfg["warmup_steps"]) / max(1, cfg["steps"] - cfg["warmup_steps"])
    low, high = cfg["min_learning_rate"], cfg["learning_rate"]
    return low + (high - low) * (1 + math.cos(math.pi * min(done, 1))) / 2


def build_optimizer(model: GPT, cfg: dict) -> torch.optim.AdamW:
    """Weight decay shrinks matrices only; shrinking the norm scales would hurt."""
    matrices = [p for p in model.parameters() if p.dim() >= 2]
    scales = [p for p in model.parameters() if p.dim() < 2]
    groups = [
        {"params": matrices, "weight_decay": cfg["weight_decay"]},
        {"params": scales, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg["learning_rate"], betas=(0.9, 0.95))


@torch.no_grad()
def estimate_loss(model: GPT, tokens: np.ndarray, batches: int, size: int, device: str) -> float:
    """Always scores the same windows, so two checkpoints can be compared."""
    model.eval()
    rng = np.random.default_rng(0)
    losses = []
    for _ in range(batches):
        ids, targets = get_batch(tokens, size, model.cfg.context, rng)
        losses.append(model.loss(ids.to(device), targets.to(device)).item())
    model.train()
    return float(np.mean(losses))


def save_checkpoint(path, **state) -> None:
    """Write to a temporary file first, so a crash cannot leave half a checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="ignore any saved checkpoint")
    args = parser.parse_args()

    config = load_config()
    cfg = config["train"]
    device = pick_device()
    torch.manual_seed(cfg["seed"])
    model = GPT(ModelConfig(**config["model"])).to(device)
    optimizer = build_optimizer(model, cfg)
    train, val = load_tokens("train"), load_tokens("val")

    step, best, history = 0, float("inf"), []
    last = ARTIFACTS / "last.pt"
    if last.exists() and not args.fresh:
        state = torch.load(last, map_location=device, weights_only=True)
        if state["config"] != config["model"]:
            raise SystemExit("the checkpoint has a different model size; use --fresh")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, best, history = state["step"], state["best"], state["history"]
        print(f"resuming at step {step}")
    print(f"{device}: {model.parameter_count() / 1e6:.1f}M parameters, {len(train):,} tokens")

    running, started, first = [], time.time(), step
    while step < cfg["steps"]:
        # The batch depends only on the step, so a resumed run sees the same data.
        rng = np.random.default_rng((cfg["seed"], step))
        ids, targets = get_batch(train, cfg["batch_size"], model.cfg.context, rng)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, cfg)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device != "cpu"):
            loss = model.loss(ids.to(device), targets.to(device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        running.append(loss.detach())
        step += 1

        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            train_loss = torch.stack(running).mean().item()
            running = []
            if not math.isfinite(train_loss):
                raise RuntimeError(f"loss became {train_loss} before step {step}")
            val_loss = estimate_loss(model, val, cfg["eval_batches"], cfg["batch_size"], device)
            speed = (step - first) * ids.numel() / (time.time() - started)
            history.append({"step": step, "train": round(train_loss, 4), "val": round(val_loss, 4)})
            print(f"step {step}: train {train_loss:.3f}  val {val_loss:.3f}  {speed:,.0f} tok/s")
            if val_loss < best:
                best = val_loss
                save_checkpoint(CHECKPOINT, model=model.state_dict(), config=config["model"])
            save_checkpoint(
                last,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                config=config["model"],
                step=step,
                best=best,
                history=history,
            )
            report = {"device": device, "parameters": model.parameter_count(), "history": history}
            REPORTS.mkdir(exist_ok=True)
            (REPORTS / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
