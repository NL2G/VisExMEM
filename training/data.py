"""Training data: reading, task prompts and sampling."""
import json

from PIL import Image

from visexmem.prompts import DECOMPOSE, VERIFY

SELECT_EVIDENCE = (
    "<SELECT_EVIDENCE> Select which numbered candidate regions are the evidence for the "
    'claim. Reply as {"selected_evidence_ids":["E1",...]} including head/target or '
    "agent/patient ids when the claim is a relation or an action."
)
EXPLAIN = (
    "<EXPLAIN> The decision is already fixed. Explain briefly which visible evidence makes "
    'the claim true or false. Do not revise the decision. Reply as {"explanation":"..."}.'
)


def read_jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_image(example):
    return Image.open(example["image"]).convert("RGB")


def verification_text(example, instruction=VERIFY):
    return (f"{instruction}\n\nCaption: {example.get('caption')}\n"
            f"Claim ({example['type']}): {example['claim']}")


def sft_example(task, example):
    """Return the prompt, the image and the target of an SFT example."""
    if task == "decomposition":  # text only
        return (f"{DECOMPOSE}\n\nCaption: {example['caption']}", None,
                json.dumps({"parts": example["parts"]}))
    image = load_image(example)
    if task == "verification":
        return verification_text(example), image, json.dumps({"decision": example["decision"]})
    if task == "evidence_selection":
        candidates = "\n".join(
            "  {}: box=[{:.0f},{:.0f},{:.0f},{:.0f}]".format(c["id"], *c["box"])
            for c in example["candidates"])
        return (f"{SELECT_EVIDENCE}\n\nClaim ({example['type']}): {example['claim']}\n"
                f"Candidates:\n{candidates}", image,
                json.dumps({"selected_evidence_ids": example["selected"]}))
    if task == "explanation":
        return (f"{EXPLAIN}\n\nClaim: {example['claim']}\n"
                f"Fixed decision: {example['decision']}", image,
                json.dumps({"explanation": example["explanation"]}))
    raise ValueError(f"unknown task: {task}")


class Stream:
    """Endless stream over a list, reshuffled after every pass if `rng` is given."""

    def __init__(self, items, rng=None):
        self.items, self.rng, self.position = list(items), rng, 0
        if not self.items:
            raise ValueError("empty training file")
        if rng:
            rng.shuffle(self.items)

    def take(self, n):
        taken = []
        while len(taken) < n:
            if self.position == len(self.items):
                if self.rng:
                    self.rng.shuffle(self.items)
                self.position = 0
            taken.append(self.items[self.position])
            self.position += 1
        return taken


def interleave(counts):
    """Spread the kinds evenly over one cycle, e.g. {"a": 2, "b": 1} -> [a, b, a]."""
    total, credit, order = sum(counts.values()), dict.fromkeys(counts, 0), []
    for _ in range(total):
        for kind, count in counts.items():
            credit[kind] += count
        kind = max(credit, key=credit.get)
        credit[kind] -= total
        order.append(kind)
    return order
