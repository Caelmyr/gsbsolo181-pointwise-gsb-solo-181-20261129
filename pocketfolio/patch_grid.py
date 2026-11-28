"""Map cover and measurement quality into an inspector's section square grid."""

from itertools import product

import numpy as np

from .colour import rgb_lab, wavelength_indices
from .cover import area_mm2, share
from .spatial import read_polygon
from .values import InputError, integer, rounded, value_range


def grid_segments(shape, station, offset):
    y,x=shape
    x0,y0=offset
    centers_x=np.arange(x)
    centers_y=np.arange(y)
    gx=np.floor((centers_x-x0)/station).astype(int)
    gy=np.floor((centers_y-y0)/station).astype(int)
    rows=[]
    for axis in (gx,gy):
        breaks=np.concatenate(([0],np.flatnonzero(np.diff(axis))+1,[len(axis)]))
        rows.append([(axis[lower],slice(lower,upper)) for lower,upper in zip(breaks[:-1],breaks[1:],strict=True)])
    return rows[0],rows[1]


def grid_layout(frame,params):
    physical=value_range(params.get("spacing_mm",.35),"Grid interval (mm)",.05,100)
    scale=frame.metadata.mm_per_pixel
    spacing=physical/scale
    if not 3<=spacing<=500:
        raise InputError("Choose a grid cell between 3 and 500 native pixels.")
    offset=(
        value_range(params.get("origin_x",0),"Grid origin column",0,frame.shape[1]-1),
        value_range(params.get("origin_y",0),"Grid origin row",0,frame.shape[0]-1),
    )
    xcells,ycells=grid_segments(frame.shape,spacing,offset)
    if len(xcells)*len(ycells)>3200:
        raise InputError("Use wider section squares to limit the number of reading cells.")
    return xcells,ycells,physical


def cover_grid(frame,params):
    polygon,region=read_polygon(params.get("points"),frame.shape)
    xcells,ycells,spacing=grid_layout(frame,params)
    indices=wavelength_indices(frame.rgb)
    blue_trace=value_range(params.get("blue_floor",.07),"Blue trace cue floor",-.6,.8)
    green=value_range(params.get("green_floor",.11),"Copper tone colour floor",-.6,.8)
    minimum=value_range(params.get("minimum_support",.73),"Cell minimum measured coverage",.02,1)
    original=region & frame.valid
    green_cue=original & (indices["amber_cue"]>=green)
    blue_trace_cue=original & ~green_cue & (indices["cobalt_cue"]>=blue_trace)
    field=np.full(frame.shape,np.nan)
    qualifies=np.zeros(frame.shape,dtype=bool)
    rows=[]
    for (cx,x),(cy,y) in product(xcells,ycells):
        block=(y,x)
        area=region[block]
        requested=int(area.sum())
        if not requested:
            continue
        use=original[block]
        count=int(use.sum())
        ratio=count/requested
        verification=ratio>=minimum
        cyan_fraction=float(blue_trace_cue[block].sum()/count) if count else None
        green_part=float(green_cue[block].sum()/count) if count else None
        if verification and count:
            field[block][use]=cyan_fraction
            qualifies[block][use]=True
        rows.append({
            "grid_column":int(cx),"grid_row":int(cy),"requested_pixels":requested,"measured_pixels":count,
            "coverage":rounded(ratio,5),"blue_trace_fraction":rounded(cyan_fraction) if cyan_fraction is not None else None,
            "green_cue_fraction":rounded(green_part) if green_part is not None else None,
            "eligible":bool(verification),
        })
    rows.sort(key=lambda row:(row["grid_row"],row["grid_column"]))
    out={
        "title":"Section-square cover",
        "annotation":polygon.tolist(),
        "statistics":{"grid_interval_mm":spacing,"active_cells":len(rows),"usable_cells":sum(q["eligible"] for q in rows),
                      "measured_pixels":int(original.sum()),"usable_pixels":int(qualifies.sum())},
        "cells":rows[:2500],"legend":"Each square lists observed support and its measured cover fraction.",
    }
    return out,{"main":field,"support":qualifies,"uncertain":original&~qualifies,"copper_tone":green_cue,"blue_trace":blue_trace_cue}


def patch_consistency(frame,params):
    polygon,selected=read_polygon(params.get("points"),frame.shape)
    xcells,ycells,step=grid_layout(frame,params)
    lab=rgb_lab(frame.rgb)
    light=lab[...,0]
    support=frame.valid & selected
    minimum=integer(params.get("minimum_samples",10),"Minimum measured cell pixels",4,30000)
    if support.sum()<minimum:
        raise InputError("Choose a larger measured window for the section-square comparison.")
    target=np.median(lab[support],axis=0)
    field=np.full(frame.shape,np.nan)
    included=np.zeros(frame.shape,dtype=bool)
    outliers=np.zeros(frame.shape,dtype=bool)
    limit=value_range(params.get("departure",12),"Cell colour difference cutoff",.1,90)
    rows=[]
    for (gx,columns),(gy,lines) in product(xcells,ycells):
        view=(lines,columns)
        valid=support[view]
        count=int(valid.sum())
        if count<minimum:
            continue
        patch=lab[view][valid]
        centre=np.median(patch,axis=0)
        separation=float(np.linalg.norm(centre-target))
        field[view][valid]=separation
        included[view][valid]=True
        if separation>=limit:
            outliers[view][valid]=True
        rows.append({"row":int(gy),"column":int(gx),"measured_pixels":count,"delta_lab":rounded(separation,4),
                     "lightness":rounded(centre[0]),"flagged_as_different":separation>=limit})
    return {
        "title":"Section-square colour agreement","annotation":polygon.tolist(),
        "statistics":{"squares_measured":len(rows),"squares_different":sum(x["flagged_as_different"] for x in rows),
                      "step_mm":step,"different_pixels":int(outliers.sum())},
        "cells":sorted(rows,key=lambda x:-x["delta_lab"])[:2500],
    }, {"main":field,"support":included,"unusual":outliers,"source_lightness":light}
