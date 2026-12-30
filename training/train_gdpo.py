"""Stage 3: evidence-aware GDPO with replay of counterfactual and SFT examples."""
import random
from itertools import cycle, islice
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

from .data import Stream, interleave, load_image, read_jsonl, verification_text
from .losses import (causal_loss, group_advantages, kl_penalty, policy_loss, ramp, reward)
from .masking import causal_views
from .model import TooLong, TrainingModel, decision_margin, token_logprobs
from .train_counterfactual import counterfactual_loss, decomposition_loss
from .utils import (RANK, WORLD, BestAdapter, arguments, finish, save_adapter, setup, share,
                    update)


def sample(vlm, inputs, max_new_tokens, temperature):
    """Sample completions. Returns the tokens, the mask of valid tokens and the texts."""
    # with gradient checkpointing switched on, generation returns broken text
    vlm.model.gradient_checkpointing_disable()
    vlm.model.config.use_cache = True
    try:
        with torch.no_grad():
            output = vlm.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=True, top_p=1.0,
                temperature=temperature, pad_token_id=vlm.tokenizer.pad_token_id)
    finally:
        vlm.model.gradient_checkpointing_enable({"use_reentrant": False})
        vlm.model.config.use_cache = False
    tokens = output[:, inputs["input_ids"].shape[1]:]
    ended = (tokens == vlm.tokenizer.eos_token_id).cumsum(dim=1)
    ended_before = ended - (tokens == vlm.tokenizer.eos_token_id).long()
    mask = (ended_before == 0) & (tokens != vlm.tokenizer.pad_token_id)
    return tokens, mask, vlm.tokenizer.batch_decode(tokens, skip_special_tokens=True)


def semantic_loss(vlm, examples, cfg):
    """Group-relative policy loss on yes/no correctness, plus the KL penalty."""
    policy_terms, kl_terms = [], []
    for example in examples:
        try:
            inputs = vlm.inputs(verification_text(example), load_image(example))
        except TooLong:
            continue
        repeated = {}
        for name, value in inputs.items():  # one row per rollout, each with its image
            repeated[name] = torch.cat([value] * cfg["rollouts"])
        tokens, mask, texts = sample(vlm, repeated, cfg["max_new_tokens"], cfg["temperature"])
        rewards = torch.tensor([reward(text, example["decision"]) for text in texts],
                               device=vlm.device)
        with torch.no_grad():
            old = token_logprobs(vlm, repeated, tokens)
        with vlm.reference("stage2"):
            reference = token_logprobs(vlm, repeated, tokens)
        new = token_logprobs(vlm, repeated, tokens)
        kl_terms.append(kl_penalty(new, reference, mask))
        if rewards.min() != rewards.max():  # equal rewards carry no signal
            policy_terms.append(
                policy_loss(new, old, group_advantages(rewards), mask, cfg["clip"]))
    if not kl_terms:
        return None
    loss = cfg["kl_weight"] * torch.stack(kl_terms).mean()
    if policy_terms:
        loss = loss + torch.stack(policy_terms).mean()
    return loss


def evidence_loss(vlm, example, seed, **settings):
    """Causal loss over five views of the image."""
    views = causal_views(load_image(example), example["evidence_box"], example["random_box"],
                         example["id"], seed)
    text = verification_text(example)
    return causal_loss(*(decision_margin(vlm, vlm.inputs(text, view)) for view in views),
                       **settings)


def groups(data, cfg):
    """Endless sequence of (kind, examples)."""
    pools = {"gdpo": data["verification"] + data["evidence"],
             "counterfactual": data["counterfactual"],
             "decomposition": data["decomposition"]}
    streams = {kind: Stream(pools[kind], random.Random(cfg["seed"])) for kind in cfg["mixture"]}
    for kind in cycle(interleave(cfg["mixture"])):
        yield kind, streams[kind].take(cfg["group_size"])


def main():
    args, cfg = arguments(last_stage=True)
    device = setup(cfg["seed"])
    data = {name: read_jsonl(path) for name, path in cfg["data"].items()}
    last = Path(args.output) / "last"  # for resuming
    vlm = TrainingModel(adapter=last if args.resume else args.adapter, device=device,
                        references={"stage1": args.sft_adapter, "stage2": args.adapter})
    best = BestAdapter(vlm, data["validation"], args.output)

    steps, accumulation = cfg["steps"], cfg["gradient_accumulation"]
    updates = steps // accumulation
    optimizer = torch.optim.AdamW(vlm.parameters, lr=cfg["learning_rate"], weight_decay=0.0)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(updates * cfg["warmup"]), updates)
    start, causal_updates = 0, 0
    if args.resume:
        state = torch.load(last / "state.pt", map_location="cpu")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start, causal_updates, best.score = (
            state["step"], state["causal_updates"], state["best"])

    progress = tqdm(range(start, steps), initial=start, total=steps, disable=RANK > 0)
    for step, (kind, group) in zip(progress, islice(groups(data, cfg), start, None)):
        torch.manual_seed(cfg["seed"] + step * WORLD + RANK)
        examples = share(group)
        scale = 1 / (WORLD * accumulation)
        if kind == "gdpo":
            loss = semantic_loss(vlm, examples, cfg["gdpo"])
            if loss is not None:
                (loss * scale).backward()
            causal = [example for example in examples if "evidence_box" in example]
            weight = cfg["causal_weight"] * ramp(causal_updates, **cfg["causal_ramp"])
            for example in causal:
                try:
                    loss = evidence_loss(vlm, example, cfg["seed"], **cfg["causal_loss"])
                except TooLong:
                    continue
                (loss * weight * scale / len(causal)).backward()
            causal_updates += bool(causal)
        else:
            for example in examples:
                try:
                    loss = (counterfactual_loss(vlm, example, **cfg["pair_loss"])
                            if kind == "counterfactual" else decomposition_loss(vlm, example))
                except TooLong:
                    continue
                (loss * scale / len(examples)).backward()
        if (step + 1) % accumulation == 0:
            update(vlm.parameters, optimizer)
            scheduler.step()
        if (step + 1) % cfg["evaluate_every"] == 0 or step + 1 == steps:
            best.validate(step + 1)
            save_adapter(vlm, last)
            if RANK == 0:
                torch.save({"optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(), "step": step + 1,
                            "causal_updates": causal_updates, "best": best.score},
                           last / "state.pt")
    finish()


if __name__ == "__main__":
    main()
