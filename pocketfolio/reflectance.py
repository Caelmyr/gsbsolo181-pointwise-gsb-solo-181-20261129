"""Flag that an original pixel's apparent tone is hard to interpret."""

import numpy as np
from scipy.ndimage import binary_closing, gaussian_filter, label

from .colour import hue_and_chroma, local_average, rgb_luma, rgb_saturation, wavelength_indices
from .cover import area_mm2, share, summaries
from .spatial import read_polygon
from .values import InputError, integer, rounded, value_range


def _compact(mask, minimum, connectivity=8):
    structure = np.ones((3, 3), dtype=bool) if connectivity == 8 else None
    labels, _ = label(mask, structure=structure)
    counts = np.bincount(labels.ravel())
    chosen = counts >= minimum
    chosen[0] = False
    return chosen[labels], labels * chosen[labels]


def glint_map(frame, params):
    outline, selected = read_polygon(params.get("points"), frame.shape)
    light = rgb_luma(frame.rgb)
    saturation = rgb_saturation(frame.rgb)
    maximum_colour = value_range(params.get("colour_limit", .28), "Maximum glint saturation", .01, .98)
    floor = value_range(params.get("light_limit", .65), "Glint light floor", .01, .99)
    novelty = value_range(params.get("departure", .17), "Minimum above local light", .01, .7)
    min_size = integer(params.get("minimum_pixels", 6), "Smallest meaningful glint", 1, 5000)
    background, supported = local_average(light, frame.valid, 4.5)
    examine = selected & supported & frame.valid
    field = light - background
    candidate = examine & (saturation <= maximum_colour) & (light >= floor) & (field >= novelty)
    glint, components = _compact(candidate, min_size)
    scale = frame.metadata.mm_per_pixel
    source_saturated = np.any(frame.rgb == 255, axis=-1) & examine
    result = {
        "title": "Specular glint",
        "annotation": outline.tolist(),
        "statistics": {
            "supported_pixels": int(examine.sum()), "glint_pixels": int(glint.sum()),
            "glint_mm2": rounded(area_mm2(glint.sum(), scale), 6),
            "clipped_colour_channels": int(source_saturated.sum()),
        },
        "patches": summaries(components, field, scale, min_size),
        "legend": "Bright low-saturation departures are marked for inspection as possible specular reflection from the detector field.",
    }
    return result, {"main": np.where(examine, field, np.nan), "support": examine, "glint": glint, "clipping": source_saturated}


def shadows(frame, params):
    outline, selected = read_polygon(params.get("points"), frame.shape)
    indices = wavelength_indices(frame.rgb)
    brightness = indices["brightness"]
    hue_weight = indices["blue"]
    radius = value_range(params.get("reference_radius", 12), "Lighting reference radius", 2, 80)
    minimum_ratio = value_range(params.get("shadow_ratio", .67), "Shadow to surroundings ratio", .1, .97)
    max_change = value_range(params.get("blue_change", .19), "Maximum shadow colour change", .01, 1.2)
    min_size = integer(params.get("minimum_pixels", 8), "Smallest shadow patch", 1, 5000)
    local_light, supported = local_average(brightness, frame.valid, radius)
    base_hue, true_hue = local_average(hue_weight, frame.valid, radius)
    valid = frame.valid & selected & supported & true_hue & (local_light >= .02)
    luma_ratio = brightness / np.maximum(local_light, .015)
    contrast = hue_weight - base_hue
    dim = valid & (luma_ratio < minimum_ratio)
    credible = dim & (np.abs(contrast) <= max_change)
    shadow, entries = _compact(credible, min_size)
    dark_colour = dim & ~credible
    scale = frame.metadata.mm_per_pixel
    return {
        "title": "Shadow interpretation", "annotation": outline.tolist(),
        "statistics":{
            "shadow_pixels":int(shadow.sum()),"dark_colour_conflict_pixels":int(dark_colour.sum()),
            "shadow_mm2":rounded(area_mm2(shadow.sum(), scale), 6),
            "original_support":int(valid.sum()),
        },
        "patches":summaries(entries, luma_ratio, scale, min_size),
        "legend":"The luma ratio describes darkness relative to its surroundings. Large colour shifts are marked separately.",
    }, {"main":np.where(valid, luma_ratio, np.nan),"support":valid,"shade":shadow,"uncertain":dark_colour,"colour_change":contrast}


def glare_gradient(frame, params):
    outline, selected = read_polygon(params.get("points"), frame.shape)
    sigma = value_range(params.get("radius", 4.2), "Local colour reference radius", 1.2, 28)
    minimum = value_range(params.get("minimum", 0.15), "Minimum channel dominance change", .01, .8)
    luma, hue, chroma = hue_and_chroma(frame.rgb)
    angles = np.radians(hue)
    x, sx = local_average(np.cos(angles) * chroma, frame.valid, sigma)
    y, sy = local_average(np.sin(angles) * chroma, frame.valid, sigma)
    reference = np.arctan2(y, x)
    angle = np.remainder(angles - reference + np.pi, 2*np.pi) - np.pi
    distance = np.abs(angle) / np.pi
    supported = selected & frame.valid & sx & sy & (chroma > 6)
    color_event = supported & (distance >= minimum)
    rows = []
    for center in (0, 90, 180, 270):
        in_range = np.abs(np.remainder(hue - center + 180, 360) - 180) < 45
        use = supported & in_range
        rows.append({"hue_degrees":center,"pixels":int(use.sum()),"deviant":int((use & color_event).sum()),
                     "median_lightness":rounded(np.median(luma[use])) if use.any() else None})
    return {
        "title":"Local hue departure","annotation":outline.tolist(),
        "statistics":{"supported_pixels":int(supported.sum()),"deviant_pixels":int(color_event.sum())},
        "directions":rows,
        "legend":"Hue is compared on a circle. Neutral source pixels lack a dependable hue and are excluded.",
    }, {"main":np.where(supported, np.degrees(angle), np.nan),"support":supported,"unusual":color_event}
