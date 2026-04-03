#!/usr/bin/env python3
"""
Distributed Data Parallel training for the small GPT-style model.

Follows PyTorch's DDP tutorial: process group setup, one DDP replica per process,
DistributedSampler for the training set, save checkpoints on one rank, and
torchrun/torch.distributed.run for launch.

See: https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html
"""

from __future__ import annotations

import argparse
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from datasets import load_dataset
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'

    # We want to be able to train our model on an `accelerator <https://pytorch.org/docs/stable/torch.html#accelerators>`__
    # such as CUDA, MPS, MTIA, or XPU.
    acc = torch.accelerator.current_accelerator()
    backend = torch.distributed.get_default_backend_for_device(acc)
    # initialize the process group
    dist.init_process_group(backend, rank=rank, world_size=world_size)

def cleanup():
    dist.destroy_process_group()


def cleanup_process_group() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DDP) else model


def make_lm_collate_fn(tokenizer: AutoTokenizer, context_length: int, *, random_crop: bool):
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    need = context_length + 1

    def collate_fn(examples: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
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

        batch = torch.stack(chunks, dim=0)
        return batch[:, :-1], batch[:, 1:]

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
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    eval_iters: int = 20,
) -> float:
    model.eval()
    losses = []
    it = iter(loader)
    for _ in range(eval_iters):
        try:
            x, y = next(it)
        except StopIteration:
            break
        x = x.to(device)
        y = y.to(device)
        out = model(input_ids=x, labels=y)
        losses.append(float(out.loss.item()))
    model.train()
    return sum(losses) / len(losses) if losses else float("nan")


def run_training_loop(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    tokenizer: AutoTokenizer,
    checkpoint_dir: Path,
    cfg: TrainConfig,
    args: argparse.Namespace,
    device: torch.device,
    *,
    rank: int,
    train_sampler: DistributedSampler | None,
) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    train_iter = iter(train_loader)
    train_epoch = 0
    params_m = sum(p.numel() for p in unwrap_model(model).parameters()) / 1e6
    if rank == 0:
        print(f"parameters: {params_m:.2f}M")

    for step in range(1, cfg.max_steps + 1):
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_epoch += 1
            if train_sampler is not None:
                train_sampler.set_epoch(train_epoch)
            train_iter = iter(train_loader)
            x, y = next(train_iter)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        out = model(input_ids=x, labels=y)
        loss = out.loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        optimizer.step()

        if step % cfg.log_interval == 0:
            print(f"rank {rank:2d} | step {step:4d} | train_loss {loss.item():.4f}")

        if step % cfg.eval_interval == 0 or step == cfg.max_steps:
            if rank == 0:
                val_loss = estimate_loss(model, val_loader, device)
                ppl = math.exp(val_loss) if not math.isnan(val_loss) and val_loss < 20 else float("inf")
                print(f"[eval] step {step:4d} | val_loss {val_loss:.4f} | ppl {ppl:.2f}")
            dist.barrier()

        if args.save_every > 0 and step % args.save_every == 0:
            if rank == 0:
                step_dir = checkpoint_dir / f"step-{step}"
                unwrap_model(model).save_pretrained(step_dir)
                tokenizer.save_pretrained(step_dir)
                print(f"[ckpt] saved {step_dir}")
            dist.barrier()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DDP training for low-resource HF LLM")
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
    return parser.parse_args()


def main(rank: int, world_size: int) -> None:
    args = parse_args()
    cfg = TrainConfig(
        max_steps=args.max_steps,
        eval_interval=args.eval_interval,
        batch_size=args.batch_size,
        lr=args.lr,
    )

    # This example doesn't support it, but when using torchrun and mulitple machines, it's
    # important to distinguish local_rank (which GPU on this machine) from rank (which unique process counting across all machines).
    local_rank = rank

    setup(rank, world_size)

    device = torch.device(f"cuda:{local_rank}") if torch.cuda.is_available() else torch.device("cpu")

    try:
        set_seed(args.seed)

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        raw = load_dataset("roneneldan/TinyStories")
        train_ds = raw["train"]
        val_ds = raw["validation"]
        if len(train_ds) == 0 or len(val_ds) == 0:
            raise ValueError("TinyStories split is empty.")

        train_sampler = DistributedSampler(train_ds, shuffle=True)

        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            sampler=train_sampler,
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

        config = GPT2Config(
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

        # create model and move it to GPU with id rank
        model = AutoModelForCausalLM.from_config(config).to(device)

        if device.type == "cuda":
            model = DDP(model, device_ids=[local_rank], output_device=local_rank)
        else:
            model = DDP(model)

        # Checkpoints are only saved on rank 0. A barrier should be inserted after every if rank == 0: block, to keep all processes in sync.
        checkpoint_dir = Path(args.checkpoint_dir)
        if rank == 0:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
        dist.barrier()

        run_training_loop(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            tokenizer=tokenizer,
            checkpoint_dir=checkpoint_dir,
            cfg=cfg,
            args=args,
            device=device,
            rank=rank,
            train_sampler=train_sampler,
        )

        if rank == 0:
            final_dir = checkpoint_dir / "final"
            unwrap_model(model).save_pretrained(final_dir)
            tokenizer.save_pretrained(final_dir)
            print(f"[ckpt] saved {final_dir}")
    finally:
        cleanup_process_group()


if __name__ == "__main__":
    import torch.multiprocessing as mp
    n_gpus = torch.accelerator.device_count()

    mp.spawn(main,
             args=(n_gpus,),
             nprocs=n_gpus,
             join=True)