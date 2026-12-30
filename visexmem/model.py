"""Load the VisExMEM adapter on top of its base vision-language model."""
import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

from .prompts import SYSTEM, TASK_TOKENS


class VisionLanguageModel:
    def __init__(self, name, device_map="auto", dtype=torch.bfloat16):
        config = PeftConfig.from_pretrained(name)
        base, revision = config.base_model_name_or_path, config.revision
        self.processor = AutoProcessor.from_pretrained(base, revision=revision)
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.add_special_tokens({"additional_special_tokens": TASK_TOKENS})
        model = AutoModelForImageTextToText.from_pretrained(
            base, revision=revision, dtype=dtype, device_map=device_map)
        model.resize_token_embeddings(len(self.tokenizer))
        self.model = PeftModel.from_pretrained(model, name).eval()
        self.device = next(self.model.parameters()).device

    def inputs(self, text, image=None):
        """Build the chat input for a text and an optional image."""
        content = [{"type": "image"}] if image is not None else []
        content.append({"type": "text", "text": text})
        messages = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                    {"role": "user", "content": content}]
        prompt = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        images = {"images": [image]} if image is not None else {}
        return self.processor(text=[prompt], return_tensors="pt", **images).to(self.device)

    def encode(self, answer):
        ids = self.tokenizer(answer, add_special_tokens=False)["input_ids"]
        return torch.tensor([ids], device=self.device)
