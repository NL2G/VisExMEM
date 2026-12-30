"""Stage 2: counterfactual refinement with replay of Stage 1 examples."""
import math
import random
from itertools import cycle

import torch
from tqdm import tqdm

from .data import Stream, interleave, load_image, read_jsonl, sft_example, verification_text
from .losses import pair_loss, verification_replay_loss
from .model import TooLong, TrainingModel, decision_margin, target_loss
from .utils import RANK, BestAdapter, arguments, finish, setup, share, update


def reference_margin(vlm, inputs):
    """Margin of the frozen Stage 1 model."""
    with vlm.reference("stage1"), vlm.evaluation():
        return decision_margin(vlm, inputs)


def counterfactual_loss(vlm, pair, **settings):
    """One supported claim and its counterfactual. `settings` go to pair_loss."""
    positive, negative = (
        vlm.inputs(verification_text({**side, "type": pair["type"]}), load_image(side))
        for side in (pair["positive"], pair["negative"]))
    reference = reference_margin(vlm, positive)
    return pair_loss(decision_margin(vlm, positive), decision_margin(vlm, negative),
                     reference, **settings)


def verification_loss(vlm, example, **settings):
    inputs = vlm.inputs(verification_text(example), load_image(example))
    reference = reference_margin(vlm, inputs)
    return verification_replay_loss(decision_margin(vlm, inputs), example["decision"] == "yes",
                                    reference, **settings)


def decomposition_loss(vlm, example):
    text, image, target = sft_example("decomposition", example)
    return target_loss(vlm, vlm.inputs(text, image), target)


def learning_rate(step, steps, peak, warmup, floor=0.1):
    """Linear warmup, then cosine decay to 10% of the peak."""
    warmup = max(1, int(steps * warmup))
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


def main():
    args, cfg = arguments()
    device = setup(cfg["seed"])
    data = {name: read_jsonl(path) for name, path in cfg["data"].items()}
    vlm = TrainingModel(adapter=args.adapter, references={"stage1": args.adapter}, device=device)
    best = BestAdapter(vlm, data["validation"], args.output)

    mixture, group, groups = cfg["mixture"], cfg["group_size"], cfg["groups_per_update"]
    streams = {kind: Stream(data[kind], random.Random(cfg["seed"])) for kind in mixture}
    order = cycle(interleave(mixture))
    losses = {
        "counterfactual": lambda pair: counterfactual_loss(vlm, pair, **cfg["pair_loss"]),
        "verification": lambda ex: verification_loss(vlm, ex, **cfg["replay_loss"]),
        "decomposition": lambda ex: decomposition_loss(vlm, ex)}

    steps = cfg["steps"]
    evaluate_every = max(1, steps // cfg["evaluations"])
    optimizer = torch.optim.AdamW(vlm.parameters, lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    for step in tqdm(range(steps), disable=RANK > 0):
        for param_group in optimizer.param_groups:
            param_group["lr"] = learning_rate(step, steps, cfg["learning_rate"], cfg["warmup"])
        for _ in range(groups):
            kind = next(order)
            for example in share(streams[kind].take(group)):
                try:
                    loss = losses[kind](example)
                except TooLong:
                    continue
                (loss / (group * groups)).backward()
        update(vlm.parameters, optimizer)
        if (step + 1) % evaluate_every == 0 or step + 1 == steps:
            best.validate(step + 1)
    finish()


if __name__ == "__main__":
    main()
