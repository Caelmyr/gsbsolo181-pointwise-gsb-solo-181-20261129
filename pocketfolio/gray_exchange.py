"""Eight-bit grey PNG exchange with a legacy single-channel detector.

The outside instrument reads only one 8-bit grey code per pixel of a single
mode-L PNG kept at the original dimensions. Colour legends, support masks,
extra channels and image borders cannot be read by that instrument, so the
delivered image never contains them. One grey code is reserved in advance to
mean "no evidence"; every other measured pixel carries the rounded
display-standard luma of the original capture. Positions the original capture
never measured are delivered with the reserved code and remain unmeasured.

Agreed grey rule (recorded with every handoff and every return review):
    G = rint(0.299 R + 0.587 G + 0.114 B), clipped to 0..255
where ``rint`` resolves an exact half tie to the nearest even code. The
agreed reading tolerance is at most one grey level.

Returned codes are never promoted past what the exchange itself proves:

* an exact returned code on a pixel that was delivered without displacement
  confirms that single original grey level;
* a one-level difference only proves the adjacent grey-level range derived
  from the returned code, never an exact value;
* a pixel whose original grey level collided with the reserved code had to be
  displaced by one level when delivered, so even an exact return there only
  certifies the two adjacent original grey levels;
* a reserved code returned at an unsupported position preserves "no evidence";
* every other response is an actual disagreement (a missing reading at a
  measured position, a reading introduced where nothing was measured, or a
  difference larger than the one-level grace).
"""

from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError

from .frame import MAX_UPLOAD
from .store import RESULT_BLOB_LIMIT, BrokenEvidence, hash_data
from .values import InputError


LUMA_WEIGHTS = (0.299, 0.587, 0.114)
GRAY_LEVELS = 256
GRACE_STEPS = 1
GRAY_RULE = "rounded sRGB gamma-space luma: rint(0.299 R + 0.587 G + 0.114 B), half ties to even"
HANDOFF_NAME = "handoff-gray.png"
RETURN_OPERATION = "gray-return"
HANDOFF_OPERATION = "gray-handoff"


def luma_gray(rgb):
    """Convert the original RGB plane to deterministic 8-bit grey codes."""
    values = np.rint(np.einsum("...k,k->...", rgb.astype(np.float64), LUMA_WEIGHTS))
    return np.clip(values, 0, GRAY_LEVELS - 1).astype(np.uint8)


def choose_sentinel(gray, valid):
    """Pick the reserved missing-evidence code least used by measured pixels.

    The least frequent grey code minimises the number of measured pixels that
    have to be displaced. Exact frequency ties resolve to the lowest code so
    the agreement is reproducible without any extra side channel.
    """
    counts = np.bincount(gray[valid], minlength=GRAY_LEVELS)
    return int(np.argmin(counts))


def encode_gray_png(codes):
    """Encode a single-channel 8-bit grey PNG with no mask, palette or border."""
    plane = np.asarray(codes, dtype=np.uint8)
    if plane.ndim != 2:
        raise BrokenEvidence("A grey exchange image must hold one scalar plane.")
    out = BytesIO()
    Image.fromarray(plane, mode="L").save(out, format="PNG", optimize=False)
    return out.getvalue()


def decode_gray_png(data, label="returned grey PNG"):
    """Strictly decode the only form the legacy instrument reads."""
    if not data or len(data) > MAX_UPLOAD:
        raise InputError(f"Choose a nonempty {label} of at most 18 MiB.")
    try:
        with Image.open(BytesIO(data)) as opened:
            if opened.format != "PNG" or getattr(opened, "n_frames", 1) != 1:
                raise InputError("The {} must be one single-frame PNG file.".format(label))
            if opened.mode != "L":
                raise InputError(
                    f"The {label} must be an 8-bit single-channel grayscale PNG; "
                    "palette, colour, alpha and multichannel forms are not accepted."
                )
            pixels = np.array(opened)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise InputError(f"The {label} cannot be decoded as a grayscale PNG.") from exc
    if pixels.dtype != np.uint8 or pixels.ndim != 2:
        raise InputError(f"The {label} does not contain 8-bit grey pixel codes.")
    return pixels


def gray_handoff(frame, params):
    """Build the deliverable grey PNG and the locally retained original record."""
    gray = luma_gray(frame.rgb)
    valid = frame.valid
    if not np.any(valid):
        raise InputError("No measured pixels are available for a grey-image handoff.")
    sentinel = choose_sentinel(gray, valid)
    counts = np.bincount(gray[valid], minlength=GRAY_LEVELS)
    collision = valid & (gray == sentinel)
    displaced = int(collision.sum())

    delivered = gray.astype(np.int32, copy=True)
    if displaced:
        # The reserved code cannot also carry a measurement, so colliding
        # measured pixels move exactly one level, inside the stated grace.
        target = sentinel + 1 if sentinel < GRAY_LEVELS - 1 else sentinel - 1
        delivered[collision] = target
    delivered[~valid] = sentinel

    png = encode_gray_png(delivered)
    digest = hash_data(png)
    measured = int(valid.sum())
    rule = {
        "gray_rule": GRAY_RULE,
        "sentinel_code": sentinel,
        "sentinel_meaning": "no evidence",
        "grace_steps": GRACE_STEPS,
        "rounding": "half ties to nearest even code",
        "image_form": "single 8-bit mode-L PNG, original dimensions, one grey code per pixel",
    }
    report = {
        "title": "Legacy grey-image handoff",
        "statistics": {
            "measured_pixels": measured,
            "unsupported_pixels": int((~valid).sum()),
            "sentinel_code": sentinel,
            "sentinel_collision_pixels": displaced,
            "exact_deliverable_pixels": measured - displaced,
            "gray_levels_used_on_measurements": int(np.count_nonzero(counts)),
            "approved_grace_steps": GRACE_STEPS,
        },
        "rule": rule,
        "delivery": {
            "file": HANDOFF_NAME, "mode": "L", "bit_depth": 8,
            "width": int(frame.shape[1]), "height": int(frame.shape[0]),
            "bytes": len(png), "sha256": digest,
        },
        "legend": (
            "The PNG carries only 8-bit grey codes at the original pixel positions. The sentinel "
            f"code {sentinel} means no evidence; unsupported positions keep it. Pixels listed as "
            "sentinel collisions were displaced by exactly one grey level and remain separately "
            "recorded here so a return can only prove their two-level range."
        ),
    }
    arrays = {
        "main": delivered, "support": valid, "original_gray": gray.astype(np.int32),
        "nudged": collision, "gaps": ~valid,
    }
    return report, arrays


def _handoff_record(handoff_arrays):
    original = np.asarray(handoff_arrays["original_gray"], dtype=np.int32)
    nudged = np.asarray(handoff_arrays["nudged"], dtype=bool)
    return original, nudged


def return_review(frame, handoff_arrays, returned, returned_sha, returned_bytes, rule):
    """Classify a returned grey PNG using the original capture and handoff record."""
    original, nudged = _handoff_record(handoff_arrays)
    if returned.shape != frame.shape:
        raise InputError(
            f"The returned grey PNG must keep the original dimensions {frame.shape[1]}×{frame.shape[0]}."
        )
    sentinel = int(rule["sentinel_code"])
    return return_classification(frame, original, nudged, sentinel, returned, returned_sha, returned_bytes)


def return_classification(frame, original, nudged, sentinel, returned, returned_sha, returned_bytes):
    valid = frame.valid
    codes = returned.astype(np.int32)
    missing = ~valid

    # Unsupported positions: the reserved code preserves the gap, anything
    # else is evidence introduced by the other side.
    withheld = missing & (returned == sentinel)
    introduced = missing & (returned != sentinel)

    # Measured positions: the reserved code means the reading was not returned.
    not_returned = valid & (returned == sentinel)
    answered = valid & (returned != sentinel)
    delta = np.zeros(frame.shape, dtype=np.int32)
    delta[answered] = np.abs(codes[answered] - original[answered])

    exact = answered & ~nudged & (delta == 0)
    approximate = answered & (delta <= GRACE_STEPS) & ~exact
    conflicting = (answered & (delta > GRACE_STEPS)) | not_returned
    if bool(np.any(valid != (exact | approximate | conflicting))) or bool(
        np.any((exact & approximate) | (exact & conflicting) | (approximate & conflicting))
    ):
        raise BrokenEvidence("The grey return classification left a measured pixel unaccounted for.")

    # Proven range derives from the returned code alone: exact answers pin one
    # level, grace answers pin the adjacent band. The local original is never
    # used to widen or sharpen what the return itself proves.
    proven_low = np.full(frame.shape, -1, dtype=np.int32)
    proven_high = np.full(frame.shape, -1, dtype=np.int32)
    proven_low[exact] = proven_high[exact] = codes[exact]
    proven_low[approximate] = np.clip(codes[approximate] - GRACE_STEPS, 0, GRAY_LEVELS - 1)
    proven_high[approximate] = np.clip(codes[approximate] + GRACE_STEPS, 0, GRAY_LEVELS - 1)

    report = {
        "title": "Legacy grey return review",
        "statistics": {
            "original_measured_pixels": int(valid.sum()),
            "original_unsupported_pixels": int(missing.sum()),
            "exact_original_code_pixels": int(exact.sum()),
            "approximate_within_one_level_pixels": int(approximate.sum()),
            "readings_not_returned_pixels": int(not_returned.sum()),
            "actual_conflicts_pixels": int(conflicting.sum()),
            "missing_evidence_preserved_pixels": int(withheld.sum()),
            "introduced_readings_pixels": int(introduced.sum()),
            "displaced_pixels_proving_two_level_range": int((approximate & nudged).sum()),
            "max_abs_grey_delta": int(delta[answered].max()) if bool(np.any(answered)) else None,
        },
        "rule": {"gray_rule": GRAY_RULE, "sentinel_code": sentinel,
                 "sentinel_meaning": "no evidence", "grace_steps": GRACE_STEPS},
        "returned_file": {"sha256": returned_sha, "bytes": len(returned_bytes), "mode": "L", "bit_depth": 8},
        "legend": (
            "Exact returns confirm the original grey code. Approximate returns differ by at most one "
            "grey level and only prove the proven_low to proven_high band; the retained original image "
            "is not used to upgrade them. A displaced pixel can only prove its two adjacent original "
            "levels. Sentinel codes at measured pixels are unreturned readings; non-sentinel codes at "
            "unsupported positions are introduced evidence; larger differences are conflicts."
        ),
    }
    arrays = {
        "main": codes, "support": valid, "exact": exact, "approximate": approximate,
        "withheld": withheld, "conflicting": conflicting, "introduced": introduced,
        "nudged": nudged, "proven_low": proven_low, "proven_high": proven_high,
    }
    return report, arrays


def record_gray_return(store, handoff, returned_data):
    """Persist an imported return PNG and its four-way review as a finding."""
    returned = decode_gray_png(returned_data)
    digest = hash_data(returned_data)
    handles = store.verify_result_sources(handoff)
    frame = store.load_frame(handles[0])
    report, arrays = return_review(
        frame, store.load_result_arrays(handoff), returned, digest, returned_data, handoff.report["rule"]
    )
    # The external file itself is content-addressed so the review can be
    # reproduced later without asking the outside instrument for it again.
    store.blobs.put(returned_data, RESULT_BLOB_LIMIT)
    report["unit"] = "8-bit grey code"
    report["default_layer"] = "conflicting"
    report["captures"] = [
        {"id": h.id, "name": h.measurement.name, "capture_time": h.measurement.captured_at} for h in handles
    ]
    params = {
        "handoff_result": handoff.id, "handoff_png_sha256": handoff.report["delivery"]["sha256"],
        "returned_png_sha256": digest, "rule": handoff.report["rule"],
    }
    result = store.create_result(handoff.workspace_id, RETURN_OPERATION, handles, params, report, arrays)
    return result, report


def reproduce_gray_return(store, result):
    """Independently rerun a saved grey return review from its stored PNG."""
    from .operations import compare_planes
    from .store import hash_data as digest_data, json_text

    handoff = store.find_result(result.params["handoff_result"])
    if handoff.workspace_id != result.workspace_id or handoff.operation != HANDOFF_OPERATION:
        raise BrokenEvidence("The grey return no longer points at its original grey handoff.")
    handles = store.verify_result_sources(result)
    frame = store.load_frame(handles[0])
    stored_hash = result.params["returned_png_sha256"]
    returned_data = store.blobs.read(stored_hash, RESULT_BLOB_LIMIT)
    if digest_data(returned_data) != stored_hash:
        raise BrokenEvidence("The stored returned grey PNG no longer matches its recorded hash.")
    returned = decode_gray_png(returned_data)
    report, arrays = return_review(
        frame, store.load_result_arrays(handoff), returned, stored_hash, returned_data, result.params["rule"]
    )
    report["unit"] = result.report.get("unit", "8-bit grey code")
    report["default_layer"] = result.report.get("default_layer", "conflicting")
    report["captures"] = result.report["captures"]
    expected = store.load_result_arrays(result)
    normalized = {
        key: np.asarray(value, dtype=expected[key].dtype) if key in expected else value for key, value in arrays.items()
    }
    files = compare_planes(expected, normalized)
    same_report = json_text(report) == json_text(result.report)
    return {
        "match": same_report and all(plane["match"] for plane in files),
        "report_match": same_report,
        "current_report_hash": digest_data(json_text(report).encode()),
        "stored_report_hash": digest_data(json_text(result.report).encode()),
        "compared_planes": files,
    }


def gray_return_direct(frame, params):
    """Placeholder handler: grey returns enter through the dedicated upload endpoint."""
    raise InputError(
        "Import a grey return through the saved grey handoff's 'Import grey return' action; "
        "the returned PNG file itself is required."
    )
