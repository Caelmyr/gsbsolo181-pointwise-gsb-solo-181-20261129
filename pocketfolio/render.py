"""Readably render image-derived planes, selected evidence and detector support."""

from dataclasses import dataclass
from io import BytesIO
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion

from .colour import luminance_from_frame
from .values import InputError, rounded, value_range


PALETTES = {
    "relief": (
        (0.0, (23, 30, 53)), (0.17, (43, 46, 80)), (0.35, (59, 66, 109)), (0.56, (98, 83, 139)),
        (0.71, (167, 115, 156)), (0.86, (222, 168, 173)), (1, (251, 221, 181)),
    ),
    "icefire": (
        (0, (10, 41, 83)), (0.16, (23, 104, 163)), (0.35, (97, 180, 222)), (0.5, (245, 246, 241)),
        (0.66, (235, 163, 147)), (0.83, (187, 58, 69)), (1, (91, 10, 33)),
    ),
    "gray": ((0.0, (22, 23, 25)), (0.5, (138, 141, 150)), (1, (251, 252, 254))),
    "moss": (
        (0, (10, 24, 26)), (0.24, (18, 67, 62)), (0.43, (22, 112, 83)), (0.62, (75, 153, 94)),
        (0.84, (171, 192, 105)), (1, (249, 239, 167)),
    ),
}

LAYERS = {
    "selection": (95, 224, 214), "cold": (72, 161, 237), "warm": (234, 132, 100),
    "uncertain": (248, 193, 70), "copper_tone": (118, 218, 125), "blue_trace": (73, 177, 224),
    "gaps": (213, 143, 235), "clipping": (222, 121, 97), "shade": (173, 124, 235),
    "edge": (250, 200, 111), "path": (154, 245, 151), "bare_substrate": (231, 212, 145),
    "ripple": (186, 217, 249), "unusual": (233, 158, 91), "glint": (253, 228, 164),
    "exact": (118, 218, 125), "approximate": (248, 193, 70), "withheld": (213, 143, 235),
    "conflicting": (222, 121, 97), "introduced": (73, 177, 224), "nudged": (250, 200, 111),
}


@dataclass(frozen=True)
class RenderRange:
    low: float
    high: float
    below: int
    inside: int
    above: int
    unsupported: int

    def payload(self):
        return {
            "minimum": rounded(self.low),
            "maximum": rounded(self.high),
            "below": self.below,
            "within": self.inside,
            "above": self.above,
            "unsupported": self.unsupported,
        }


def render_limits(matrix, valid, low=None, high=None, *, symmetric=False):
    supported = valid & np.isfinite(matrix)
    if not np.any(supported):
        automatic = (0.0, 1.0)
    else:
        automatic = np.percentile(matrix[supported], [2, 98])
    minimum = float(automatic[0]) if low in ("", None) else value_range(low, "Palette lower limit", -10000, 10000)
    maximum = float(automatic[1]) if high in ("", None) else value_range(high, "Palette upper limit", -10000, 10000)
    if symmetric and low in ("", None) and high in ("", None):
        extent = max(abs(minimum), abs(maximum), 0.025)
        minimum, maximum = -extent, extent
    if maximum - minimum < 0.0001:
        if low not in ("", None) and high not in ("", None):
            raise InputError("The upper palette limit has to exceed the lower limit.")
        centre = (minimum + maximum) * 0.5
        minimum, maximum = centre - 0.05, centre + 0.05
    total = int(supported.sum())
    below = int(np.count_nonzero(supported & (matrix < minimum)))
    above = int(np.count_nonzero(supported & (matrix > maximum)))
    return RenderRange(minimum, maximum, below, total - below - above, above, int(supported.size - total))


def palette_rgb(scale, palette_name):
    try:
        control = PALETTES[palette_name]
    except KeyError as exc:
        raise InputError("Choose an available evidence palette.") from exc
    positions, colors = zip(*control, strict=True)
    channels = [np.interp(scale, positions, values) for values in zip(*colors, strict=True)]
    return np.stack(channels, axis=-1).astype(np.uint8)


def heatmap(matrix, valid, settings=None):
    opts = settings or {}
    values = matrix.astype(float, copy=False)
    valid = valid.astype(bool, copy=False) & np.isfinite(values)
    palette = opts.get("palette", "relief")
    interval = render_limits(values, valid, opts.get("low"), opts.get("high"), symmetric=palette == "icefire")
    scaled = np.clip((np.where(valid, values, interval.low) - interval.low) / (interval.high - interval.low), 0, 1)
    rgb = palette_rgb(scaled, palette)
    y, x = np.indices(matrix.shape)
    invalid = ((x // 4 + y // 4) % 2) != 0
    rgb[~valid & invalid] = (64, 77, 91)
    rgb[~valid & ~invalid] = (37, 44, 52)
    return rgb, interval


def decorate_layer(image, mask, color, *, fill=0.13, outline=0.82):
    edge = mask & ~binary_erosion(mask)
    output = image.astype(float)
    output[mask] = (1 - fill) * output[mask] + fill * np.array(color)
    output[edge] = (1 - outline) * output[edge] + outline * np.array(color)
    return np.rint(output).astype(np.uint8)


def result_image(arrays, options=None, layer=None):
    image, used = heatmap(arrays["main"], arrays["support"], options)
    if layer and layer in LAYERS:
        mask = arrays.get(layer)
        if mask is None or mask.shape != image.shape[:2] or mask.dtype != bool:
            raise InputError("This result has no selected evidence overlay.")
        image = decorate_layer(image, mask, LAYERS[layer])
    return image, used


def inspection_view(frame, mode, settings):
    if mode == "original":
        return checker_raw(frame.rgb, frame.valid), None
    if mode == "support":
        foreground = np.where(frame.valid[..., None], np.array([115, 194, 164]), np.array([55, 61, 72]))
        return foreground.astype(np.uint8), None
    if mode == "luminance":
        plane, valid = luminance_from_frame(frame)
        return heatmap(plane, valid, settings)
    raise InputError("Choose original photo, support or luminance viewing.")


def checker_raw(rgb, support):
    data = rgb.copy()
    y, x = np.indices(support.shape)
    half = ((x // 5 + y // 5) % 2) != 0
    data[~support & half] = (71, 77, 82)
    data[~support & ~half] = (42, 49, 58)
    return data


def png_bytes(image):
    out = BytesIO()
    Image.fromarray(image).save(out, format="PNG", optimize=False)
    return out.getvalue()


def legend_ticks(minimum, maximum, maximum_ticks=6):
    extent = maximum - minimum
    if extent < 1e-7:
        return [minimum]
    ideal = extent / (maximum_ticks - 1)
    power = 10 ** math.floor(math.log10(ideal))
    interval = next(v * power for v in (1, 2, 2.5, 5, 10) if v * power >= ideal)
    starts = math.ceil(minimum / interval) * interval
    return list(np.arange(starts, maximum + interval * 1e-6, interval))


def result_plate(image, interval, palette_name, title, detail):
    core = Image.fromarray(image)
    ratio = max(1.0, min(4.0, 720.0 / core.width))
    core = core.resize((round(core.width * ratio), round(core.height * ratio)), Image.Resampling.NEAREST)
    body = Image.new("RGB", (max(440, core.width) + 40, core.height + 150), (248, 248, 242))
    body.paste(core, (20, 56))
    draw = ImageDraw.Draw(body)
    font = ImageFont.load_default()
    draw.text((20, 15), title[:95], fill=(18, 28, 34), font=font)
    draw.text((20, 34), detail[:110], fill=(68, 82, 87), font=font)
    ramp_width = min(body.width - 40, 450)
    ramp = palette_rgb(np.linspace(0, 1, ramp_width), palette_name)
    ramp = np.repeat(ramp[None, :, :], 16, axis=0)
    bar_top = core.height + 80
    body.paste(Image.fromarray(ramp), (20, bar_top))
    for value in legend_ticks(interval.low, interval.high):
        x = int((ramp_width - 1) * (value - interval.low) / (interval.high - interval.low)) + 20
        draw.line((x, bar_top + 16, x, bar_top + 22), fill=(21, 30, 36))
        draw.text((x, bar_top + 26), f"{value:g}", fill=(21, 30, 36), font=font, anchor="mt")
    return np.asarray(body)


def histogram_review(frame, params):
    data, valid = luminance_from_frame(frame)
    rgb, interval = heatmap(data, valid, params)
    lower = valid & (data < interval.low)
    upper = valid & (data > interval.high)
    good = valid & ~lower & ~upper
    bounds = np.linspace(interval.low, interval.high, 14)
    hist, edges = np.histogram(data[good], bins=bounds)
    values = [
        {"minimum": float(lo), "maximum": float(hi), "pixels": int(count)}
        for lo, hi, count in zip(edges[:-1], edges[1:], hist, strict=True)
    ]
    return {
        "title": "Image tone clipping",
        "statistics": interval.payload(),
        "distribution": values,
        "palette": params.get("palette", "relief"),
        "legend": "The display interval is separate from original optical luminance.",
    }, {"main": data, "support": valid, "cold": lower, "warm": upper}
