"""Command line, multi-GPU helpers, updates and validation."""
import argparse
import datetime
import os

import torch
import torch.distributed as dist
import yaml

from .data import load_image, verification_text
from .model import TooLong, decision_margin

RANK = int(os.environ.get("RANK", 0))
WORLD = int(os.environ.get("WORLD_SIZE", 1))


def arguments(first_stage=False, last_stage=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True, help="folder for the trained adapter")
    if first_stage:
        parser.add_argument("--base", required=True, help="base model")
        parser.add_argument("--revision", help="revision of the base model")
    else:
        parser.add_argument("--adapter", required=True, help="adapter of the previous stage")
    if last_stage:
        parser.add_argument("--sft-adapter", required=True, help="adapter of Stage 1")
        parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    with open(args.config) as file:
        return args, yaml.safe_load(file)


def setup(seed):
    """Join the other processes, seed this one and return its device."""
    gpu = torch.cuda.is_available()
    device = f"cuda:{os.environ.get('LOCAL_RANK', 0)}" if gpu else "cpu"
    if gpu:
        torch.cuda.set_device(device)
    if WORLD > 1:
        dist.init_process_group("nccl" if gpu else "gloo",
                                timeout=datetime.timedelta(minutes=60))
    torch.manual_seed(seed + RANK)
    return device


def share(group):
    """The part of a group of examples that this GPU processes."""
    return group[RANK::WORLD]


def log(message):
    if RANK == 0:
        print(message, flush=True)


def update(parameters, optimizer, max_norm=1.0):
    """Sum the gradients over all GPUs, clip them and take one optimizer step."""
    for p in parameters:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        if WORLD > 1:
            dist.all_reduce(p.grad)
    norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm)
    if not torch.isfinite(norm):
        raise RuntimeError("the gradient is not finite")
    if norm > 0:  # zero if every example of this update was skipped
        optimizer.step()
    optimizer.zero_grad()


def save_adapter(vlm, path):
    if RANK == 0:
        vlm.save(path)
    if WORLD > 1:
        dist.barrier()


def balanced_accuracy(vlm, examples):
    """Mean of the accuracies on supported and contradicted claims."""
    counts = torch.zeros(4, dtype=torch.float64, device=vlm.device)
    with vlm.evaluation():
        for example in share(examples):
            try:
                inputs = vlm.inputs(verification_text(example), load_image(example))
            except TooLong:
                continue
            is_yes = example["decision"] == "yes"
            counts[2 * is_yes] += (decision_margin(vlm, inputs) > 0).item() == is_yes
            counts[2 * is_yes + 1] += 1
    if WORLD > 1:
        dist.all_reduce(counts)
    no_correct, no_total, yes_correct, yes_total = counts.tolist()
    return (no_correct / max(no_total, 1) + yes_correct / max(yes_total, 1)) / 2


class BestAdapter:
    """Keep the adapter with the best validation accuracy."""

    def __init__(self, vlm, examples, path, score=-1.0):
        self.vlm, self.examples, self.path, self.score = vlm, examples, path, score

    def validate(self, step):
        score = balanced_accuracy(self.vlm, self.examples)
        log(f"step {step}: balanced accuracy {score:.4f} (best so far {self.score:.4f})")
        if score > self.score:
            self.score = score
            save_adapter(self.vlm, self.path)


def finish():
    if WORLD > 1:
        dist.barrier()
        dist.destroy_process_group()
