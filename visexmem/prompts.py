"""Prompts and task tokens. The model was trained with exactly these strings."""

TASK_TOKENS = ["<DECOMPOSE>", "<VERIFY>", "<SELECT_EVIDENCE>", "<PAIRWISE_VERIFY>"]

SYSTEM = (
    "You are VisExMEM, a compositional visual-alignment verifier. "
    "You always reply with a single valid JSON object and nothing else."
)
DECOMPOSE = (
    "<DECOMPOSE> Decompose the caption into atomic, self-contained visual claims. Each part "
    "must be independently checkable and keep attributes fused to their object "
    '("red bicycle", never a bare "red"). Reply as '
    '{"parts":[{"part_id":..,"text":..,"type":..,"parent_part_id":..,'
    '"head_part_id":..,"target_part_id":..}]}.'
)
VERIFY = (
    "<VERIFY> Decide whether the given claim is true of the image. "
    'Reply as {"decision":"yes"} or {"decision":"no"}.'
)
EVIDENCE_CUE = (
    "A colored box is drawn on the image marking the region most relevant to this "
    "claim. Use it as a hint, but judge the claim against the whole image."
)
ANSWERS = ('{"decision":"yes"}', '{"decision":"no"}')
