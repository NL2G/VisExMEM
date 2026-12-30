"""Stage 1: multi-task SFT on decomposition, verification, evidence selection and explanation."""
import math
import random
from itertools import cycle

import torch
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

from .data import Stream, interleave, read_jsonl, sft_example
from .model import TooLong, TrainingModel, target_loss
from .utils import RANK, arguments, finish, log, save_adapter, setup, share, update

GROUP = 8  # consecutive examples of the same task


def main():
    args, cfg = arguments(first_stage=True)
    device = setup(cfg["seed"])
    data = {task: read_jsonl(path) for task, path in cfg["data"].items()}
    vlm = TrainingModel(args.base, args.revision, device=device)

    for phase in cfg["phases"]:
        tasks, batch = phase["tasks"], phase["batch_size"]
        rng = random.Random(cfg["seed"])
        streams = {task: Stream(data[task], rng) for task in tasks}
        order = cycle(interleave(tasks))
        examples = sum(len(data[task]) for task in tasks)
        steps = math.ceil(examples / batch)
        optimizer = torch.optim.AdamW(vlm.parameters, lr=phase["learning_rate"],
                                      weight_decay=0.0)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, int(steps * cfg["warmup"]), steps)
        log(f"tasks {list(tasks)}: {examples} examples")
        for _ in tqdm(range(max(1, examples // batch)), disable=RANK > 0):
            for _ in range(batch // GROUP):
                task = next(order)
                for example in share(streams[task].take(GROUP)):
                    text, image, target = sft_example(task, example)
                    try:
                        loss = target_loss(vlm, vlm.inputs(text, image), target)
                    except TooLong:
                        continue
                    (loss / batch).backward()
            update(vlm.parameters, optimizer)
            scheduler.step()
        save_adapter(vlm, args.output)
    finish()


if __name__ == "__main__":
    main()
