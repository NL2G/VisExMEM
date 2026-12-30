"""The trainable model: base model, task tokens and LoRA adapter."""
from contextlib import contextmanager

import torch
from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor

from visexmem.model import VisionLanguageModel
from visexmem.prompts import ANSWERS, TASK_TOKENS
from visexmem.verification import answer_score, token_logprobs

MAX_LENGTH = 2048
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"])


class TooLong(Exception):
    """The example does not fit into MAX_LENGTH tokens and is skipped."""


class TrainingModel(VisionLanguageModel):
    """Start a new adapter on `base`, or continue training an existing `adapter`.

    references: frozen adapters to load next to it, as {name: path}.
    """

    def __init__(self, base=None, revision=None, adapter=None, references=None,
                 device="cuda"):
        if adapter:
            config = PeftConfig.from_pretrained(adapter)
            base, revision = config.base_model_name_or_path, config.revision
        self.processor = AutoProcessor.from_pretrained(base, revision=revision)
        self.tokenizer = self.processor.tokenizer
        model = AutoModelForImageTextToText.from_pretrained(
            base, revision=revision, dtype=torch.bfloat16, device_map=device)
        self.tokenizer.add_special_tokens(
            {"additional_special_tokens": TASK_TOKENS + ["<EXPLAIN>"]})
        model.resize_token_embeddings(len(self.tokenizer))
        model.gradient_checkpointing_enable({"use_reentrant": False})
        model.enable_input_require_grads()
        model.config.use_cache = False
        if adapter:
            self.model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
        else:
            self.model = get_peft_model(model, LoraConfig(revision=revision, **LORA))
        for name, path in (references or {}).items():
            self.model.load_adapter(path, name, is_trainable=False)
        self.model.set_adapter("default")
        self.model.train()
        self.device = next(self.model.parameters()).device
        self.parameters = [p for p in self.model.parameters() if p.requires_grad]

    def inputs(self, text, image=None):
        inputs = super().inputs(text, image)
        if inputs["input_ids"].shape[1] > MAX_LENGTH:
            raise TooLong
        return inputs

    @contextmanager
    def reference(self, name):
        """Use a frozen reference adapter inside this block."""
        self.model.set_adapter(name)
        try:
            with torch.no_grad():
                yield
        finally:
            self.model.set_adapter("default")

    @contextmanager
    def evaluation(self):
        """Switch dropout off inside this block."""
        self.model.eval()
        try:
            with torch.no_grad():
                yield
        finally:
            self.model.train()

    def save(self, path):
        self.model.save_pretrained(path, selected_adapters=["default"],
                                   save_embedding_layers=False)


def target_loss(vlm, inputs, target):
    """Cross-entropy of a target text, averaged over its tokens."""
    target = vlm.encode(target + vlm.tokenizer.eos_token)
    if inputs["input_ids"].shape[1] + target.shape[1] > MAX_LENGTH:
        raise TooLong
    return -answer_score(vlm, inputs, target)


def decision_margin(vlm, inputs):
    """log p(yes) - log p(no) at the position of the decision word."""
    yes, no = (vlm.encode(answer) for answer in ANSWERS)
    position = int((yes[0] != no[0]).nonzero()[0])
    words = torch.stack([yes[0, position], no[0, position]])
    inputs = dict(inputs)
    prefix = yes[:, :position]
    inputs["input_ids"] = torch.cat([inputs["input_ids"], prefix], dim=1)
    inputs["attention_mask"] = torch.cat(
        [inputs["attention_mask"], torch.ones_like(prefix)], dim=1)
    if "mm_token_type_ids" in inputs:
        inputs["mm_token_type_ids"] = torch.cat(
            [inputs["mm_token_type_ids"], torch.zeros_like(prefix)], dim=1)
    logits = vlm.model(**inputs, logits_to_keep=1).logits[0, -1].float()
    return logits[words[0]] - logits[words[1]]


__all__ = ["TooLong", "TrainingModel", "decision_margin", "target_loss", "token_logprobs"]
