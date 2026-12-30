"""Step 2: localize visual evidence for a claim with GroundingDINO."""
import torch
from PIL import ImageDraw
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

MODEL = "IDEA-Research/grounding-dino-base"
REVISION = "12bdfa3120f3e7ec7b434d90674b3396eccf88eb"
BOX_THRESHOLD, TEXT_THRESHOLD = 0.30, 0.25
MAX_BOXES = {"object": 1, "attribute": 1, "action": 2, "relation": 2, "count": 4}
BOX_COLOR, BOX_WIDTH = (255, 0, 40), 4


class Grounder:
    def __init__(self, device):
        self.device = device
        self.processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            MODEL, revision=REVISION).to(device).eval()

    @torch.no_grad()
    def __call__(self, image, claim, claim_type):
        """Find the image regions for a claim, as [x0, y0, x1, y1] pixel boxes."""
        if claim_type == "negation":  # nothing to locate for an absent object
            return []
        query = claim.strip().lower()
        query = query if query.endswith(".") else query + "."
        inputs = self.processor(
            images=image, text=query, return_tensors="pt").to(self.device)
        found = self.processor.post_process_grounded_object_detection(
            self.model(**inputs), inputs["input_ids"], threshold=BOX_THRESHOLD,
            text_threshold=TEXT_THRESHOLD, target_sizes=[image.size[::-1]])[0]
        width, height = image.size
        boxes = []
        ranked = sorted(zip(found["scores"].tolist(), found["boxes"].tolist()),
                        key=lambda item: item[0], reverse=True)
        for _, (x0, y0, x1, y1) in ranked:
            x0, y0 = max(0.0, x0), max(0.0, y0)
            x1, y1 = min(float(width), x1), min(float(height), y1)
            if x1 <= x0 or y1 <= y0:
                continue
            x0, y0, x1, y1 = (int(round(v)) for v in (x0, y0, x1, y1))
            boxes.append([x0, y0, min(max(x1, x0 + 1), width), min(max(y1, y0 + 1), height)])
        return boxes[:MAX_BOXES.get(claim_type, 1)]


def draw_boxes(image, boxes):
    """Return a copy of the image with the evidence boxes drawn on it."""
    image = image.copy()
    draw = ImageDraw.Draw(image)
    for box in boxes:
        draw.rectangle(box, outline=BOX_COLOR, width=BOX_WIDTH)
    return image
