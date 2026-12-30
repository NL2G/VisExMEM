"""Losses of the counterfactual, GDPO and evidence stages."""
import json

import torch
import torch.nn.functional as F


# Stage 2: counterfactual refinement

def pair_loss(positive, negative, reference=None, gamma=3.0, tau_pos=3.0, tau_neg=2.0,
              keep=1.0, w_pair=1.0, w_pos=0.5, w_neg=0.5):
    """Separate the margins of a supported claim and its counterfactual.

    reference: margin of the supported claim before this stage. If given, the claim may
    lose at most `keep` of it.
    """
    target = tau_pos if reference is None else max(tau_pos, float(reference) - keep)
    return (w_pair * F.relu(gamma - (positive - negative))
            + w_pos * F.relu(target - positive)
            + w_neg * F.relu(negative + tau_neg))


def verification_replay_loss(margin, is_yes, reference, weight=0.5, rho=0.25, floor=1.5):
    """Binary cross-entropy, plus a penalty when a correct decision becomes weaker."""
    sign = 1.0 if is_yes else -1.0
    loss = F.softplus(-sign * margin)
    reference = sign * float(reference)
    if reference > 0:  # the reference model was correct
        loss = loss + weight * F.relu(max(floor, (1 - rho) * reference) - sign * margin)
    return loss


# Stage 3: evidence-aware GDPO

def reward(completion, decision, correct=1.0, incorrect=-1.0, invalid=-1.25):
    """Reward a sampled answer. Anything but {"decision": "yes"/"no"} is invalid."""
    try:
        answer = json.loads(completion)
        valid = isinstance(answer, dict) and set(answer) == {"decision"}
        answer = answer["decision"].strip().lower() if valid else None
    except (json.JSONDecodeError, AttributeError):
        answer = None
    if answer not in ("yes", "no"):
        return invalid
    return correct if answer == decision else incorrect


def group_advantages(rewards, eps=1e-4):
    """Normalize the rewards of one rollout group."""
    return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + eps)


def policy_loss(new, old, advantages, mask, clip=0.2):
    """Clipped policy loss. Inputs are (rollouts, tokens), advantages (rollouts,)."""
    ratio, advantages = torch.exp(new - old), advantages.unsqueeze(1)
    gain = torch.min(ratio * advantages, ratio.clamp(1 - clip, 1 + clip) * advantages)
    return -token_mean(gain, mask).mean()


def kl_penalty(new, reference, mask):
    difference = reference - new
    return token_mean(torch.exp(difference) - difference - 1, mask).mean()


def token_mean(values, mask):
    return (values * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)


def causal_loss(full, without_evidence, without_random, only_evidence, only_random,
                gamma_comp=0.25, gamma_drop=0.25, gamma_suff=0.75, gamma_max=1.0,
                w_comp=1.0, w_drop=0.5, w_suff=1.0, w_suff_drop=0.25):
    """The evidence must matter more than a random region. Inputs are margins."""
    drop_evidence, drop_random = full - without_evidence, full - without_random
    return (w_comp * F.softplus(gamma_comp - (drop_evidence - drop_random))
            + w_drop * F.softplus(gamma_drop - drop_evidence)
            + w_suff * F.softplus(gamma_suff - (only_evidence - only_random))
            + w_suff_drop * F.softplus((full - only_evidence) - gamma_max))


def ramp(updates_done, length, maximum):
    """Increase a loss weight linearly from 0 to its maximum."""
    return min(maximum, maximum * updates_done / length)
