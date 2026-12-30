"""Step 3: verify a claim against the image and its localized evidence."""
import torch

from .grounding import draw_boxes
from .prompts import ANSWERS, EVIDENCE_CUE, VERIFY


@torch.no_grad()
def verify(vlm, image, text, claim, claim_type, boxes=()):
    """Support for one claim in [0, 1]: sigmoid(score(yes) - score(no))."""
    instruction = VERIFY
    if boxes:
        image = draw_boxes(image, boxes)
        instruction = f"{VERIFY} {EVIDENCE_CUE}"
    inputs = vlm.inputs(
        f"{instruction}\n\nCaption: {text}\nClaim ({claim_type}): {claim}", image)
    yes, no = (answer_score(vlm, inputs, vlm.encode(answer)) for answer in ANSWERS)
    return torch.softmax(torch.stack([yes, no]), dim=0)[0].item()


def answer_score(vlm, inputs, answer):
    """Mean log-probability of the answer tokens."""
    return token_logprobs(vlm, inputs, answer).mean()


def token_logprobs(vlm, inputs, answer):
    """Log-probability of each answer token given the input."""
    inputs = dict(inputs)
    inputs["input_ids"] = torch.cat([inputs["input_ids"], answer], dim=1)
    inputs["attention_mask"] = torch.cat(
        [inputs["attention_mask"], torch.ones_like(answer)], dim=1)
    if "mm_token_type_ids" in inputs:
        inputs["mm_token_type_ids"] = torch.cat(
            [inputs["mm_token_type_ids"], torch.zeros_like(answer)], dim=1)
    logits = vlm.model(**inputs, logits_to_keep=answer.shape[1] + 1).logits[:, :-1]
    logprobs = torch.log_softmax(logits.float(), dim=-1)
    return logprobs.gather(2, answer.unsqueeze(-1)).squeeze(-1)
