"""Sheet-cover summaries from visible image evidence and user reference patches."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, label

from .colour import centre_spread, rgb_lab, wavelength_indices
from .spatial import distance_to_invalid, read_polygon
from .values import InputError, integer, mapping, member, rounded, sequence, text_value, value_range


COVER_NAMES = {"blue_trace": "Blue trace", "bare_substrate": "Pale copper_tone", "copper_tone": "Copper tone", "opaque": "Dark material"}


def area_mm2(pixels, scale):
    return pixels * (scale) ** 2


def share(part, full):
    return rounded(part / full, 5) if full else None


def summaries(labels, value, scale, minimum=1, maximum=25):
    mask = np.isfinite(value)
    entries = []
    counts = np.bincount(np.asarray(labels).ravel())
    yy, xx = np.indices(labels.shape)
    for i in np.argsort(-counts, kind="stable"):
        if len(entries) == maximum:
            break
        if i == 0 or counts[i] < minimum:
            continue
        present = labels == i
        y, x = yy[present], xx[present]
        points = value[present & mask]
        entries.append(
            {
                "patch": int(i), "samples": int(counts[i]), "area_mm2": rounded(area_mm2(counts[i], scale), 5),
                "centre": [rounded(x.mean()), rounded(y.mean())],
                "field_median": rounded(np.median(points)) if len(points) else None,
                "bounds": [int(x.min()), int(y.min()), int(x.max()), int(y.max())],
            }
        )
    return entries


@dataclass(frozen=True)
class DetectorColourReference:
    name: str
    colour: np.ndarray
    spread: np.ndarray
    pixels: int
    boundary: list

    def show(self):
        return {
            "class": self.name, "title": COVER_NAMES[self.name],
            "observed_pixels": self.pixels, "reference_lab": [rounded(v, 2) for v in self.colour],
            "variation_lab": [rounded(v, 2) for v in self.spread], "outline": self.boundary,
        }


def training_samples(frame, training):
    requirements = sequence(training, "Labeled cover reference patches", 2, 8)
    colour = rgb_lab(frame.rgb)
    assigned = np.zeros(frame.shape, dtype=bool)
    by_class = {}
    for record in requirements:
        row = mapping(record, "Surface class reference")
        category = member(row.get("land"), COVER_NAMES, "Cover type")
        block, area = read_polygon(row.get("points"), frame.shape)
        mask = area & frame.valid
        if np.any(assigned & mask):
            raise InputError("Measured training pixels cannot be assigned to two patch records.")
        assigned |= mask
        if int(mask.sum()) < 6:
            raise InputError("Every class reference patch needs at least six measured pixels.")
        by_class.setdefault(category, []).append((block.tolist(), colour[mask]))
    if len(by_class) < 2:
        raise InputError("At least two different section types must be labeled.")
    result = []
    for name, parts in by_class.items():
        joined = np.concatenate([pair[1] for pair in parts])
        centre, spread = centre_spread(joined)
        result.append(DetectorColourReference(name, centre, np.maximum(2.0, spread), len(joined), parts[0][0]))
    return colour, result


def classify_pixels(colour, references, cutoff, margin):
    planes = []
    for group in references:
        signed = (colour - group.colour) / group.spread
        planes.append(np.linalg.norm(signed, axis=-1))
    distances = np.stack(planes)
    position = np.argsort(distances, axis=0)
    low = np.take_along_axis(distances, position[:1], axis=0)[0]
    second = np.take_along_axis(distances, position[1:2], axis=0)[0]
    separated = second - low
    known = (low <= cutoff) & (separated >= margin)
    return position[0], known, separated, low


def classify_cover(frame, params):
    outline, selected = read_polygon(params.get("points"), frame.shape)
    source, references = training_samples(frame, params.get("training"))
    cutoff = value_range(params.get("distance_cutoff", 5), "Largest colour distance", 0.2, 30)
    margin = value_range(params.get("ambiguity", 1.1), "Colour decision clearance", 0, 20)
    best, known, confidence, distance = classify_pixels(source, references, cutoff, margin)
    measured = selected & frame.valid
    keep = measured & known
    unknown = measured & ~known
    categories = []
    scale = frame.metadata.mm_per_pixel
    for i, ref in enumerate(references):
        current = keep & (best == i)
        pixels = int(current.sum())
        categories.append(
            {"class": ref.name, "label": COVER_NAMES[ref.name], "measured_pixels": pixels,
             "fraction_of_selected": share(pixels, selected.sum()), "area_mm2": rounded(area_mm2(pixels, scale), 4)}
        )
    return {
        "title": "Material by reference colour",
        "annotation": outline.tolist(),
        "statistics": {
            "selected_pixels": int(selected.sum()), "supported_pixels": int(measured.sum()),
            "classifiable_pixels": int(keep.sum()), "inconclusive_pixels": int(unknown.sum()),
            "class_count": len(references),
        },
        "categories": categories,
        "references": [group.show() for group in references],
        "legend": "Class assignment requires an original measurement and separation from alternative colour references.",
    }, {
        "main": np.where(measured, confidence, np.nan), "support": measured,
        "uncertain": unknown, "category": np.where(keep, best + 1, 0),
        "best_colour_distance": distance,
    }


def area_ledger(frame, params):
    outline, selected = read_polygon(params.get("points"), frame.shape)
    requested = int(selected.sum())
    present = frame.valid & selected
    scale = frame.metadata.mm_per_pixel
    warm_floor = value_range(params.get("warm_floor", 0.10), "Orange dye contrast", -0.5, 1)
    blue_floor = value_range(params.get("blue_floor", 0.06), "Blue trace cue index", -0.6, 0.8)
    values = wavelength_indices(frame.rgb)
    darkest = value_range(params.get("blue_trace_brightness", 0.74), "Maximum blue_trace patch brightness", 0.02, 0.95)
    magenta_cue = present & (values["amber_cue"] >= warm_floor)
    blue_trace_area = present & ~magenta_cue & (values["cobalt_cue"] >= blue_floor) & (values["brightness"] < darkest)
    bare_substrate = present & ~magenta_cue & ~blue_trace_area
    rows = []
    for title, area in [("Copper tone cue", magenta_cue), ("Blue trace cue", blue_trace_area), ("Other visible board tone", bare_substrate), ("Unmeasured", selected & ~frame.valid)]:
        size = int(area.sum())
        rows.append({
            "mark": title, "pixels": size, "share_of_selected": share(size, requested),
            "physical_area_mm2": rounded(area_mm2(size, scale), 6),
        })
    total = int(present.sum())
    ratio = total / requested if requested else 0
    minimum = value_range(params.get("minimum_cover", .75), "Required measured coverage", 0.05, 1)
    note = "Enough original detector measurements support this area." if ratio >= minimum else "The area includes too much missing source evidence."
    return {
        "title": "Inspection scan area ledger", "annotation": outline.tolist(),
        "statistics": {
            "requested_pixels": requested, "measured_pixels": total, "measured_share": rounded(ratio, 5),
            "selected_area_mm2": rounded(area_mm2(requested, scale), 6),
        },
        "classes": rows,
        "decision": {"usable": bool(ratio >= minimum and total > 0), "reason": note},
    }, {"main": np.where(present, values["amber_cue"], np.nan), "support": present, "copper_tone": magenta_cue, "blue_trace": blue_trace_area, "selection": selected}


def survey_gap(frame, params):
    outline, selected = read_polygon(params.get("points"), frame.shape)
    covered = frame.valid & selected
    missing = selected & ~frame.valid
    pick = value_range(params.get("reliable_margin_mm", 1.0), "Required measured edge distance (mm)", 0, 1000)
    scale = frame.metadata.mm_per_pixel
    distance = np.where(covered, distance_to_invalid(covered, scale), np.nan)
    core = covered & (distance >= pick)
    labelled, count = label(missing)
    holes = summaries(labelled, np.zeros(frame.shape), scale, minimum=3)
    periphery = selected & ~binary_erosion(selected)
    return {
        "title": "Original coverage gaps",
        "annotation": outline.tolist(),
        "statistics": {
            "selected_pixels": int(selected.sum()), "unmeasured_pixels": int(missing.sum()),
            "missing_regions": int(count), "missing_mm2": rounded(area_mm2(missing.sum(), scale), 4),
            "reliable_interior_pixels": int(core.sum()), "missing_boundary_pixels": int(np.count_nonzero(periphery & missing)),
        },
        "gaps": holes,
        "legend": "Distance in millimetres to the nearest unmeasured or out-of-area pixel centre.",
    }, {"main": distance, "support": covered, "gaps": missing, "selection": core}
