"""Colour and exposure measurements on the original inspection scan image grid."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from .spatial import read_polygon, rectangle
from .values import InputError, integer, rounded, value_range


RGB_TO_XYZ = np.array([
    [.4124564, .3575761, .1804375],
    [.2126729, .7151522, .0721750],
    [.0193339, .1191920, .9503041],
])
WHITE = np.array([.95047, 1.0, 1.08883])


def srgb_to_linear(image):
    values = np.asarray(image, dtype=float) / 255.0
    return np.where(values <= 0.04045, values / 12.92, ((values + .055) / 1.055) ** 2.4)


def linear_to_srgb(image):
    values = np.clip(image, 0, 1)
    srgb = np.where(values <= .0031308, 12.92 * values, 1.055 * values ** (1 / 2.4) - .055)
    return np.uint8(np.rint(255 * srgb))


def rgb_luma(image):
    return np.einsum("...k,k->...", srgb_to_linear(image), RGB_TO_XYZ[1])


def rgb_lab(image):
    relative = np.einsum("...k,jk->...j", srgb_to_linear(image), RGB_TO_XYZ) / WHITE
    conversion = np.where(relative > (6 / 29) ** 3, np.cbrt(relative), relative / (3 * (6 / 29) ** 2) + 4 / 29)
    x, y, z = np.moveaxis(conversion, -1, 0)
    return np.stack([116 * y - 16, 500 * (x - y), 200 * (y - z)], axis=-1)


def hue_and_chroma(image):
    lab = rgb_lab(image)
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    return lab[..., 0], hue, chroma


def rgb_saturation(image):
    source = np.asarray(image, dtype=float)
    high, low = np.max(source, axis=-1), np.min(source, axis=-1)
    return np.divide(high - low, high, out=np.zeros_like(high), where=high > 0)


def wavelength_indices(image):
    rgb = srgb_to_linear(image)
    red, green, blue = np.moveaxis(rgb, -1, 0)
    chromatic_green = np.divide(2 * green - red - blue, red + green + blue + .005)
    wet_blue = np.divide(blue - red, blue + red + .005)
    brightness = np.einsum("...k,k->...", rgb, RGB_TO_XYZ[1])
    blue_trace = .46 - brightness
    warmth = (red - (green + blue) / 2) / (red + green + blue + .005)
    copper_tone = warmth * np.clip((brightness - .21) / .32, 0, 1)
    colourfulness = np.sqrt((red - green) ** 2 + (green - blue) ** 2 + (blue - red) ** 2)
    return {
        "green": chromatic_green,
        "cobalt_cue": blue_trace,
        "amber_cue": copper_tone, "blue": wet_blue,
        "colourfulness": colourfulness, "brightness": brightness,
    }


def centre_spread(values):
    median = np.median(values, axis=0)
    dispersion = 1.4826 * np.median(np.abs(values - median), axis=0)
    return median, dispersion


def quantile_list(values, percentiles=(5, 25, 50, 75, 95)):
    if values.size == 0:
        return [None] * len(percentiles)
    return [rounded(item, 5) for item in np.percentile(values, percentiles)]


def _numeric_channels(names, colours):
    rows = []
    for i, name in enumerate(names):
        samples = colours[:, i]
        low, _, median, _, high = quantile_list(samples)
        rows.append({
            "channel": name, "lower_p05": low, "median": median, "upper_p95": high,
            "mean": rounded(np.mean(samples), 3) if samples.size else None,
            "spread": rounded(np.std(samples), 3) if samples.size else None,
        })
    return rows


def patch_colour(frame, params):
    shape, selected = read_polygon(params.get("points"), frame.shape)
    fields = rgb_lab(frame.rgb)
    lightness = fields[..., 0]
    valid = selected & frame.valid
    pixel_count = int(valid.sum())
    if not pixel_count:
        raise InputError("The chosen colour patch has no physically supported pixels.")
    palette = fields[valid]
    plane = frame.rgb[valid]
    median, variation = centre_spread(palette)
    maximum = value_range(params.get("maximum_chroma", 10.5), "Colour departure limit", 0, 125)
    distance = np.linalg.norm(fields - median, axis=-1)
    unusual = valid & (distance >= maximum)
    chroma = np.hypot(fields[..., 1], fields[..., 2])
    rows = _numeric_channels(["R", "G", "B"], plane)
    rows.extend(_numeric_channels(["Lightness", "Green/red component", "Blue/yellow component"], palette))
    return {
        "title": "Colour patch readings",
        "annotation": shape.tolist(),
        "statistics": {
            "requested_pixels": int(selected.sum()), "supported_pixels": pixel_count,
            "median_lightness": rounded(median[0]), "median_chroma": rounded(np.median(chroma[valid])),
            "lightness_mad": rounded(variation[0]), "colour_departure_pixels": int(unusual.sum()),
        },
        "channels": rows,
        "legend": "L* comes from the actual display-standard RGB of the supported source pixels.",
    }, {"main": np.where(valid, lightness, np.nan), "support": valid, "unusual": unusual, "chroma": chroma}


@dataclass(frozen=True)
class NeutralReference:
    gains: np.ndarray
    current_rgb: np.ndarray
    ref_linear: float
    usable: int
    raw_spread: np.ndarray
    clipping_caution: bool


def select_neutral(frame, selected, maximum):
    actual = selected & frame.valid
    samples = srgb_to_linear(frame.rgb[actual])
    if len(samples) < 6:
        raise InputError("At least six measured pixels are needed in the neutral target.")
    target, variation = centre_spread(samples)
    if target.min() < 0.02 or target.max() > 0.95:
        raise InputError("Use a neutral target with measurable values away from full black and white.")
    reference = float(np.exp(np.mean(np.log(target))))
    gains = reference / target
    limitation = bool(np.any(gains > maximum))
    gains = np.clip(gains, 1 / maximum, maximum)
    return NeutralReference(gains, target, reference, len(samples), variation, limitation)


def neutral_balance(frame, params):
    shape, selected = read_polygon(params.get("points"), frame.shape)
    maximum = value_range(params.get("gain_limit", 1.55), "Maximum channel multiplier", 1, 3.5)
    neutral = select_neutral(frame, selected, maximum)
    linear = srgb_to_linear(frame.rgb)
    corrected = neutral.gains * linear
    clipped = frame.valid & np.any(corrected > 1, axis=-1)
    corrected_lab = rgb_lab(linear_to_srgb(corrected))
    before_lab = rgb_lab(frame.rgb)
    departure = np.linalg.norm(corrected_lab - before_lab, axis=-1)
    check = selected & frame.valid
    result = corrected_lab[..., 0]
    return {
        "title": "Neutral-panel balance",
        "annotation": shape.tolist(),
        "statistics": {
            "reference_pixels": neutral.usable, "neutral_level": rounded(neutral.ref_linear, 5),
            "limited_gains": neutral.clipping_caution, "clipped_pixels": int(clipped.sum()),
            "raw_field_delta_lab": rounded(np.median(departure[frame.valid])),
        },
        "gains": [
            {
                "channel": channel, "gain": rounded(g, 5), "raw_median_linear": rounded(x, 5),
                "raw_target_mad": rounded(d, 5),
            }
            for channel, g, x, d in zip("RGB", neutral.gains, neutral.current_rgb, neutral.raw_spread, strict=True)
        ],
        "legend": "Readings are corrected colour lightness. Out-of-gamut pixels stay explicitly marked.",
    }, {
        "main": np.where(frame.valid, result, np.nan), "support": frame.valid,
        "selection": check, "clipping": clipped, "departure": departure,
        "red_adjusted": corrected[..., 0], "green_adjusted": corrected[..., 1], "blue_adjusted": corrected[..., 2],
    }


def local_average(data, valid, sigma, limit=0.65):
    smooth = gaussian_filter(np.where(valid, data, 0), sigma=sigma, mode="constant")
    divisor = gaussian_filter(valid.astype(float), sigma=sigma, mode="constant")
    mean = np.divide(smooth, divisor, out=np.zeros_like(smooth), where=divisor > 0)
    return mean, divisor >= limit


def exposure_falloff(frame, params):
    border, selected = read_polygon(params.get("points"), frame.shape)
    image = rgb_luma(frame.rgb)
    sigma = value_range(params.get("radius", 12), "Illumination averaging radius", 1, 75)
    limit = value_range(params.get("limit", 0.18), "Allowed relative exposure falloff", 0.02, 0.8)
    broad, supported = local_average(image, frame.valid, sigma)
    use = frame.valid & supported & selected
    if np.count_nonzero(use) < 12:
        raise InputError("Draw an area with usable exposure evidence.")
    target = np.percentile(broad[use], 80)
    expected = np.maximum(target, 0.08)
    relative = np.where(use, broad / expected, np.nan)
    dim = use & (relative < 1 - limit)
    tallies = []
    h, w = frame.shape
    for name, section in [
        ("upper left", (slice(0, h // 2), slice(0, w // 2))),
        ("upper right", (slice(0, h // 2), slice(w // 2, w))),
        ("lower left", (slice(h // 2, h), slice(0, w // 2))),
        ("lower right", (slice(h // 2, h), slice(w // 2, w))),
    ]:
        valid = use[section]
        values = relative[section][valid]
        tallies.append({
            "zone": name, "samples": int(valid.sum()), "relative_light": rounded(np.median(values), 5) if len(values) else None,
            "below_limit": int(np.count_nonzero(dim[section])),
        })
    return {
        "title": "Broad exposure consistency", "annotation": border.tolist(),
        "statistics": {"checkable_pixels": int(use.sum()), "dim_pixels": int(dim.sum()), "reference_light": rounded(target, 5)},
        "quadrants": tallies,
        "legend": "The relative field is compared with the supported upper exposure quantile.",
    }, {"main": relative, "support": use, "shade": dim}


def inspect_point(frame, x, y, aperture):
    height, width = frame.shape
    col = integer(x, "Pixel column", 0, width - 1)
    row = integer(y, "Pixel row", 0, height - 1)
    radius = integer(aperture, "Reading radius", 0, 30)
    row_range = slice(max(0, row - radius), min(height, row + radius + 1))
    column_range = slice(max(0, col - radius), min(width, col + radius + 1))
    rows, cols = np.ogrid[row_range.start : row_range.stop, column_range.start : column_range.stop]
    disk = (rows - row) ** 2 + (cols - col) ** 2 <= radius ** 2
    good = disk & frame.valid[row_range, column_range]
    pixels = frame.rgb[row_range, column_range][good]
    native = frame.rgb[row, col].tolist() if frame.valid[row, col] else None
    lab = rgb_lab(pixels)
    centre, dispersion = centre_spread(lab) if len(lab) else ([], [])
    return {
        "x": col, "y": row, "aperture_radius": radius, "valid": int(good.sum()), "requested": int(disk.sum()),
        "centre_rgb": native, "median_rgb": [rounded(item, 1) for item in np.median(pixels, axis=0)] if len(pixels) else None,
        "median_lab": [rounded(item) for item in centre] if len(centre) else None,
        "mad_lab": [rounded(item) for item in dispersion] if len(dispersion) else None,
    }


def luminance_from_frame(frame):
    light = rgb_luma(frame.rgb)
    return np.where(frame.valid, light, np.nan), frame.valid


def robust_location(values):
    return centre_spread(values)
