"""Image views with an evidence region or a random region removed or kept."""
import hashlib

from PIL import Image, ImageFilter


def clamp(box, size):
    width, height = size
    x0, x1 = (int(round(max(0.0, min(float(v), width)))) for v in (box[0], box[2]))
    y0, y1 = (int(round(max(0.0, min(float(v), height)))) for v in (box[1], box[3]))
    return x0, y0, min(max(x1, x0 + 1), width), min(max(y1, y0 + 1), height)


def choose_mask(name, box, seed):
    """Pick blurring (returns the radius) or local-mean filling (None), fixed per example."""
    digest = hashlib.sha256(f"{name}|0|{seed}".encode()).hexdigest()
    if int(digest[:8], 16) % 2:
        return None
    side = min(max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1]))
    return round(max(4.0, 0.25 * side), 3)


def remove(image, box, radius):
    """Blur the box, or fill it with the mean color around it if radius is None."""
    x0, y0, x1, y1 = clamp(box, image.size)
    result = image.copy()
    if radius is not None:
        region = image.crop((x0, y0, x1, y1)).filter(ImageFilter.GaussianBlur(radius))
    else:
        dx, dy = round((x1 - x0) * 0.25), round((y1 - y0) * 0.25)
        around = image.crop((max(0, x0 - dx), max(0, y0 - dy),
                             min(image.width, x1 + dx), min(image.height, y1 + dy)))
        if not (around.width and around.height):
            around = image
        color = around.resize((1, 1), Image.BILINEAR).getpixel((0, 0))
        region = Image.new(image.mode, (x1 - x0, y1 - y0), color)
    result.paste(region, (x0, y0))
    return result


def keep_only(image, box, radius):
    """Mask the whole image except the box."""
    box = clamp(box, image.size)
    result = remove(image, (0, 0, *image.size), radius)
    result.paste(image.crop(box), box[:2])
    return result


def causal_views(image, evidence, random_box, name, seed):
    """Full image, without evidence / random region, only evidence / random region."""
    radius = choose_mask(name, evidence, seed)
    return (image, remove(image, evidence, radius), remove(image, random_box, radius),
            keep_only(image, evidence, radius), keep_only(image, random_box, radius))
