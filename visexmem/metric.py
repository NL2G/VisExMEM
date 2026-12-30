"""The full metric: decompose, localize, verify, average."""
from PIL import Image

from .decomposition import decompose
from .grounding import Grounder
from .model import VisionLanguageModel
from .verification import verify


class VisExMEM:
    def __init__(self, model="subha-roy/VisExMEM-9B", **model_kwargs):
        self.vlm = VisionLanguageModel(model, **model_kwargs)
        self.ground = Grounder(self.vlm.device)

    def score(self, image, text, claims=None):
        """Score an image-text pair.

        image:  a file path or a PIL image
        text:   the caption or prompt
        claims: optional list of {"claim": ..., "type": ...}; by default the model
                decomposes the text itself

        Returns the global score in [0, 1] and, for each claim, its type, score and
        evidence boxes ([x0, y0, x1, y1] in pixels).
        """
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        image = image.convert("RGB")
        results = []
        for item in claims or decompose(self.vlm, text):
            boxes = self.ground(image, item["claim"], item["type"])
            support = verify(self.vlm, image, text, item["claim"], item["type"], boxes)
            results.append({**item, "score": support, "boxes": boxes})
        return {"score": sum(r["score"] for r in results) / len(results), "claims": results}
