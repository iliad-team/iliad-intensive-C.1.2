#!/usr/bin/env python3
"""
A simple training script for a small GPT-style model with optional W&B tracking.

Run with `python src/solutions/wandb_train.py`
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config

import wandb


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_lm_collate_fn(tokenizer: AutoTokenizer, context_length: int, *, random_crop: bool):
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    need = context_length

    def collate_fn(examples: list[dict]) -> torch.Tensor:
        chunks: list[torch.Tensor] = []
        for ex in examples:
            ids = tokenizer(
                ex["text"],
                return_attention_mask=False,
                add_special_tokens=False,
            ).input_ids
            if len(ids) < need:
                ids = ids + [pad_id] * (need - len(ids))
            elif len(ids) > need:
                start = random.randint(0, len(ids) - need) if random_crop else 0
                ids = ids[start : start + need]
            chunks.append(torch.tensor(ids, dtype=torch.long))

        # One tensor: the model shifts it internally to form the targets.
        return torch.stack(chunks, dim=0)

    return collate_fn


@dataclass
class TrainConfig:
    max_steps: int = 1000
    eval_interval: int = 100
    log_interval: int = 20
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0


@torch.no_grad()
def estimate_loss(
    model: AutoModelForCausalLM,
    loader: DataLoader,
    device: torch.device,
    eval_iters: int = 20,
) -> float:
    model.eval()
    losses = []
    it = iter(loader)
    for _ in range(eval_iters):
        try:
            x = next(it)
        except StopIteration:
            break
        x = x.to(device)
        # HF causal LMs shift labels internally, so token[1..n] used to predict token[n+1]
        out = model(input_ids=x, labels=x)
        losses.append(float(out.loss.item()))
    model.train()
    return sum(losses) / len(losses) if losses else float("nan")


def run_training_loop(
    model: AutoModelForCausalLM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    tokenizer: AutoTokenizer,
    checkpoint_dir: Path,
    cfg: TrainConfig,
    args: argparse.Namespace,
    device: torch.device,
    run: wandb.sdk.wandb_run.Run | None = None,
) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    train_iter = iter(train_loader)
    parameter_count_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"parameters: {parameter_count_m:.2f}M")
    if run is not None:
        run.log({"model/parameters_m": parameter_count_m}, step=0)

    for step in range(1, cfg.max_steps + 1):
        try:
            x = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x = next(train_iter)
        x = x.to(device, non_blocking=True)

        # Forward pass
        out = model(input_ids=x, labels=x)
        loss = out.loss

        # Backprop and optimizer step
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        optimizer.step()

        # Print training loss
        if step % cfg.log_interval == 0:
            train_loss = loss.item()
            print(f"step {step:4d} | train_loss {train_loss:.4f}")
            if run is not None:
                run.log(
                    {
                        "train/loss": train_loss,
                        "train/grad_norm": float(grad_norm),
                        "train/lr": optimizer.param_groups[0]["lr"],
                    },
                    step=step,
                )

        # Evaluate and print validation loss
        if step % cfg.eval_interval == 0 or step == cfg.max_steps:
            val_loss = estimate_loss(model, val_loader, device)
            ppl = math.exp(val_loss) if not math.isnan(val_loss) and val_loss < 20 else float("inf")
            print(f"[eval] step {step:4d} | val_loss {val_loss:.4f} | ppl {ppl:.2f}")
            if run is not None:
                run.log({"eval/loss": val_loss, "eval/perplexity": ppl}, step=step)

        # Save intermediate checkpoints
        if args.save_every > 0 and step % args.save_every == 0:
            step_dir = checkpoint_dir / f"step-{step}"
            model.save_pretrained(step_dir)
            tokenizer.save_pretrained(step_dir)
            print(f"[ckpt] saved {step_dir}")
            if run is not None:
                run.log_artifact(str(step_dir), name=f"checkpoint-step-{step}", type="model")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Low-resource HF LLM training loop")
    parser.add_argument("--tokenizer-name", type=str, default="gpt2")
    parser.add_argument("--context-length", type=int, default=128)
    parser.add_argument("--n-embd", type=int, default=192, help="hidden size")
    parser.add_argument("--n-head", type=int, default=4, help="attention heads")
    parser.add_argument("--n-layer", type=int, default=4, help="number of transformer layers")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--save-every", type=int, default=0, help="Save every N steps; 0 disables periodic saves")

    parser.add_argument("--wandb-project", type=str, default="illiad-ml-eng-track-b")
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument("--wandb-notes", type=str, default="")
    parser.add_argument("--wandb-tags", nargs="*", default=[])
    parser.add_argument(
        "--wandb-mode",
        type=str,
        default=None,
        help="Optional W&B mode (for example: online, offline, disabled)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainConfig(
        max_steps=args.max_steps,
        eval_interval=args.eval_interval,
        batch_size=args.batch_size,
        lr=args.lr,
    )

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw = load_dataset("roneneldan/TinyStories")
    train_ds = raw["train"]
    val_ds = raw["validation"]
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError("TinyStories split is empty.")

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        collate_fn=make_lm_collate_fn(tokenizer, args.context_length, random_crop=True),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        collate_fn=make_lm_collate_fn(tokenizer, args.context_length, random_crop=False),
    )

    model_config = GPT2Config(
        vocab_size=tokenizer.vocab_size,
        n_positions=args.context_length,
        n_ctx=args.context_length,
        n_embd=args.n_embd,
        n_layer=args.n_layer,
        n_head=args.n_head,
        resid_pdrop=args.dropout,
        embd_pdrop=args.dropout,
        attn_pdrop=args.dropout,
        bos_token_id=tokenizer.bos_token_id or tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    model = AutoModelForCausalLM.from_config(model_config).to(device)
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    wandb_config = {
        "tokenizer_name": args.tokenizer_name,
        "context_length": args.context_length,
        "n_embd": args.n_embd,
        "n_head": args.n_head,
        "n_layer": args.n_layer,
        "dropout": args.dropout,
        "max_steps": args.max_steps,
        "eval_interval": args.eval_interval,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "num_workers": args.num_workers,
        "checkpoint_dir": str(checkpoint_dir),
        "save_every": args.save_every,
        "weight_decay": cfg.weight_decay,
        "max_grad_norm": cfg.max_grad_norm,
        "device": str(device),
        "dataset": "roneneldan/TinyStories",
    }

    with wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_run_name,
        notes=args.wandb_notes,
        tags=args.wandb_tags,
        config=wandb_config,
        mode=args.wandb_mode,
    ) as run:
        run_training_loop(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            tokenizer=tokenizer,
            checkpoint_dir=checkpoint_dir,
            cfg=cfg,
            args=args,
            device=device,
            run=run,
        )

        final_dir = checkpoint_dir / "final"
        model.save_pretrained(final_dir)
        tokenizer.save_pretrained(final_dir)
        print(f"[ckpt] saved {final_dir}")
        run.log_artifact(str(final_dir), name="final-model", type="model")


if __name__ == "__main__":
    main()
