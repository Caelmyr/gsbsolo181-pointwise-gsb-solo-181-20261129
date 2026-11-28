"""Measured footprints, boundary texture, and morphology of boundary marks."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, label
from scipy.spatial import ConvexHull, QhullError

from .colour import wavelength_indices
from .cover import area_mm2
from .spatial import distance_to_invalid, read_polygon
from .transects import evidence_plane
from .values import InputError, integer, member, rounded, value_range


@dataclass(frozen=True)
class ShapeObservation:
    origin: list
    box: list
    area_mm2: float
    perimeter_mm: float
    extent_mm: float
    aspect: float | None
    bearing: float | None
    solid_fraction: float | None
    around_unknown: int


def _rim(mask):
    values=np.pad(mask.astype(np.int8),1)
    return int(np.count_nonzero(np.diff(values,axis=0))+np.count_nonzero(np.diff(values,axis=1)))


def measure_shape(selection, support, scale):
    y,x=np.nonzero(selection)
    ordered=np.column_stack([x,y])
    centre=ordered.mean(axis=0)
    deviations=ordered-centre
    if len(ordered)>1:
        cov=deviations.T@deviations/max(1,len(ordered)-1)
        eigen, direction=np.linalg.eigh(cov)
        leading=direction[:,-1]
        orientation=float(np.degrees(np.arctan2(leading[1],leading[0]))%180)
        aspect=float(np.sqrt(eigen[-1]/max(eigen[0],.25)))
        axes=deviations@leading
        length=(axes.max()-axes.min()+1)*scale
    else:
        orientation=aspect=None
        length=scale
    solidity=None
    if len(ordered)>=4:
        rim_y,rim_x=np.nonzero(selection & ~binary_erosion(selection))
        rim=np.column_stack([rim_x,rim_y])
        expanded=np.vstack([rim+d for d in ((-.5,-.5),(.5,.5),(.5,-.5),(-.5,.5))])
        try:
            envelope=ConvexHull(expanded)
            solidity=min(1,len(ordered)/max(1e-6,envelope.volume))
        except QhullError:
            pass
    contact=int(np.count_nonzero(binary_dilation(selection)&~support))
    return ShapeObservation(
        centre.tolist(),[int(x.min()),int(y.min()),int(x.max()),int(y.max())],
        area_mm2(len(ordered),scale),_rim(selection)*scale,length,aspect,orientation,solidity,contact,
    )


def _selector(frame,params):
    measure=member(params.get("descriptor","blue_trace"),("blue_trace","copper_tone","shade"),"Image cue")
    if measure=="blue_trace":
        field=evidence_plane(frame)
        value=value_range(params.get("threshold",.041),"Blue trace-cue floor",-.9,1)
        polarity=True
    elif measure=="copper_tone":
        field=wavelength_indices(frame.rgb)["amber_cue"]
        value=value_range(params.get("threshold",.13),"Copper tone colour floor",-.9,1)
        polarity=True
    else:
        field=wavelength_indices(frame.rgb)["brightness"]
        value=value_range(params.get("threshold",.16),"Shadow luminance ceiling",.01,1)
        polarity=False
    return measure,field,value,polarity


def outlines(frame,params):
    boundary,region=read_polygon(params.get("points"),frame.shape)
    method,field,threshold,polarity=_selector(frame,params)
    measured=region & frame.valid
    related=measured & ((field>=threshold) if polarity else (field<=threshold))
    diagonal=integer(params.get("adjacency",4),"Adjacency",4,8)
    if diagonal not in (4,8):
        raise InputError("Choose four or eight neighbour directions.")
    structure=np.ones((3,3),dtype=bool) if diagonal==8 else None
    labels,count=label(related,structure=structure)
    sizes=np.bincount(labels.ravel(),minlength=count+1)
    minimum=integer(params.get("min_pixels",12),"Smallest reportable footprint",2,30000)
    order=np.argsort(-sizes,kind="stable")
    active=sizes>=minimum
    active[0]=False
    highlighted=active[labels]
    known=[]
    for key in order[:40]:
        if not active[key]:
            continue
        part=labels==key
        shape=measure_shape(part,frame.valid,frame.metadata.mm_per_pixel)
        known.append({
            "feature":int(key),"pixels":int(sizes[key]),"area_mm2":rounded(shape.area_mm2,6),
            "perimeter_mm":rounded(shape.perimeter_mm,4),"axial_length_mm":rounded(shape.extent_mm,3),
            "elongation":rounded(shape.aspect,3) if shape.aspect else None,
            "bearing_degrees":rounded(shape.bearing,3) if shape.bearing is not None else None,
            "filled_envelope":rounded(shape.solid_fraction,4) if shape.solid_fraction is not None else None,
            "touches_unmeasured_pixels":shape.around_unknown,"bounds":shape.box,"centre":shape.origin,
        })
    return {
        "title":"Measured footprint shapes",
        "annotation":boundary.tolist(),
        "statistics":{
            "candidate_features":int(np.count_nonzero(active)), "measured_pixels":int(measured.sum()),
            "selected_feature_pixels":int(highlighted.sum()),"threshold":threshold,
        },
        "descriptor":method,"footprints":known,
        "legend":"Sizes use the outline of measured image pixels. Missing support remains separate from shape evidence.",
    }, {"main":np.where(measured,field,np.nan),"support":measured,"selection":highlighted,"footprint_labels":labels}


def footprint_core(frame,params):
    polygon,region=read_polygon(params.get("points"),frame.shape)
    method,field,threshold,polarity=_selector(frame,params)
    sampled=region & frame.valid
    qualified=sampled & ((field>=threshold) if polarity else (field<=threshold))
    margin=value_range(params.get("margin_mm",.35),"Required inner margin (mm)",.0,1000)
    scale=frame.metadata.mm_per_pixel
    distances=distance_to_invalid(qualified,scale)
    inner=qualified & (distances>=margin)
    outer=qualified & ~binary_erosion(qualified)
    cover=qualified.sum()
    return {
        "title":"Footprint inner support",
        "annotation":polygon.tolist(),
        "statistics":{"edge_pixels":int(outer.sum()),"inner_pixels":int(inner.sum()),
           "missing_margin":int(np.count_nonzero(qualified&~inner)),
           "largest_inner_margin_mm":rounded(distances.max(),4),"inner_share":rounded(inner.sum()/cover,5) if cover else None},
        "descriptor":method,
        "legend":"Interior distance uses only measured pixels with the selected cue and the recorded section scale.",
    }, {"main":np.where(sampled,distances,np.nan),"support":sampled,"selection":inner,"edge":outer}
