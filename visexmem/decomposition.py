"""Step 1: split a text into typed atomic claims."""
import json

import torch

from .prompts import DECOMPOSE


@torch.no_grad()
def decompose(vlm, text, max_new_tokens=2048):
    """Split the text into typed atomic claims. The image is not used."""
    inputs = vlm.inputs(f"{DECOMPOSE}\n\nCaption: {text}")
    output = vlm.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                pad_token_id=vlm.tokenizer.pad_token_id)
    reply = vlm.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:],
                                 skip_special_tokens=True)
    try:
        parts = json.loads(reply[reply.find("{"):reply.rfind("}") + 1])["parts"]
        claims = [{"claim": p["text"].strip(), "type": p.get("type") or "object"}
                  for p in parts if (p.get("text") or "").strip()]
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        claims = []
    if not claims:
        raise ValueError(f"The text could not be decomposed into claims: {text!r}")
    return claims
