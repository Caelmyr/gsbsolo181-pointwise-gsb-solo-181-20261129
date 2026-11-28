"""Independent native inspection of removable fixture tray liners."""
import numpy as np
from scipy.ndimage import label

from .colour import luminance_from_frame, rgb_lab
from .cover import share,summaries
from .spatial import read_polygon
from .pocket_layout import box_for,box_members,original_grid,validated_bounds
from .values import InputError,integer,rounded,value_range


def liner_summaries(lux,valid,scope,limit):
    samples=lux[scope&valid]
    if len(samples):
        q10,median,q90=np.percentile(samples,[10,50,90])
        spread=rounded(q90-q10,7)
        typical=rounded(median,7)
    else:
        spread=typical=None
    return {"selected_pixels":int(scope.sum()),"observed_pixels":len(samples),
            "original_coverage":share(len(samples),scope.sum()),
            "pale_pixels":int(np.count_nonzero(samples>=limit)),
            "typical_light":typical,"central_eighty_percent_span":spread}


def liner_cutoff(options):
    return value_range(options.get("liner_light",.53),"Pale tray liner threshold",0.,1.)


def liner_report(frame,options,bounds,title,ledger=False):
    scope,outline=box_members(frame.shape,bounds)
    lux,valid=luminance_from_frame(frame)
    seen=scope&valid
    light=liner_cutoff(options)
    report={"title":title,"annotation":outline,"statistics":liner_summaries(lux,valid,scope,light),
            "legend":"Reads the original removable liner with actual source coverage."}
    if ledger:
        report["guidance"]={"bounds_xyxy":bounds,"grid":list(frame.shape),"orientation":frame.metadata.orientation,
                            "scale_mm":frame.metadata.mm_per_pixel,"liner_light":light}
    return report,{"main":np.where(seen,lux,np.nan),"support":seen,
                   "selection":seen&(lux>=light),"uncertain":scope&~valid}


def liner_ledger(frame,options):
    return liner_report(frame,options,box_for(frame,options),"Liner condition ledger",True)


def liner_repeat(frame,options):
    guide=options.get("liner_finding")
    if guide is None:
        return liner_report(frame,options,box_for(frame,options),"Liner condition repeat")
    if guide.get("grid")!=list(frame.shape) or guide.get("orientation")!=frame.metadata.orientation:
        raise InputError("Pick a same-grid original liner image.")
    return liner_report(frame,guide,validated_bounds(frame,guide["bounds_xyxy"]),"Liner condition repeat")


def liner_bands(frame,options):
    bounds=box_for(frame,options)
    scope,outline=box_members(frame.shape,bounds)
    lux,valid=luminance_from_frame(frame)
    left,top,right,bottom=bounds
    stride=integer(options.get("band_px",10),"Original liner band width",1,100)
    light=liner_cutoff(options)
    rows=[]
    for y in range(top,bottom+1,stride):
        stop=min(y+stride,bottom+1)
        patch=np.s_[y:stop,left:right+1]
        rows.append({"original_row_start":y,"original_row_end":stop-1,
                     **liner_summaries(lux[patch],valid[patch],scope[patch],light)})
    seen=scope&valid
    return {"title":"Native liner bands","annotation":outline,"bands":rows,
            "statistics":{"liner_bands":len(rows),"observed_pixels":int(seen.sum())},
            "legend":"Keeps native reflected brightening and original support separate in each band."}, {
        "main":np.where(seen,lux,np.nan),"support":seen,"selection":seen&(lux>=light)}


def dark_marks(frame,options):
    outline,scope=read_polygon(options.get("points"),frame.shape)
    lux,valid=luminance_from_frame(frame)
    seen=scope&valid
    cutoff=value_range(options.get("dark_limit",.22),"Maximum liner dark scuff light",0.,1.)
    dark=seen&(lux<=cutoff)
    groups,n=label(dark)
    minimum=integer(options.get("minimum_pixels",6),"Minimum scuff size",1,16000)
    marks=summaries(groups,lux,frame.metadata.mm_per_pixel,minimum,120)
    return {"title":"Native liner scuffs","annotation":outline.tolist(),"components":marks,
            "statistics":{"observed_pixels":int(seen.sum()),"original_dark_pixels":int(dark.sum()),
                          "groups":n,"listed_groups":len(marks)},
            "legend":"Groups measured dark pixels without interpreting unmeasured areas as scuffs."}, {
        "main":np.where(seen,lux,np.nan),"support":seen,
        "selection":np.isin(groups,[item["patch"] for item in marks]),"uncertain":scope&~valid}


def liner_cells(frame,options):
    outline,scope=read_polygon(options.get("points"),frame.shape)
    seen=scope&frame.valid
    lab=rgb_lab(frame.rgb)
    stride=integer(options.get("cell_px",14),"Native material cell size",3,120)
    displayed=np.full(frame.shape,np.nan)
    rows=[]
    for y in range(0,frame.shape[0],stride):
        for x in range(0,frame.shape[1],stride):
            part=np.s_[y:y+stride,x:x+stride]
            keep=seen[part]
            native=lab[part][keep]
            if not len(native):
                continue
            typical=np.median(native,axis=0)
            displayed[part][keep]=typical[0]
            rows.append({"original_x":x,"original_y":y,"observed_pixels":len(native),
                         "median_lab":[rounded(q,7) for q in typical]})
    return {"title":"Native liner colour cells","annotation":outline.tolist(),"cells":rows,
            "statistics":{"reported_cells":len(rows),"observed_pixels":int(seen.sum())},
            "legend":"Reads Lab values independently for fixed material cells."}, {
        "main":displayed,"support":seen,"selection":seen}


def repeat_change(first,second,options):
    original_grid(first,second)
    outline,scope=read_polygon(options.get("points"),first.shape)
    a,va=luminance_from_frame(first)
    b,vb=luminance_from_frame(second)
    seen=scope&va&vb
    change=np.where(seen,b-a,np.nan)
    limit=value_range(options.get("liner_change",.085),"Minimum true liner light shift",0.,1.)
    up=seen&(change>=limit)
    down=seen&(change<=-limit)
    return {"title":"Paired liner change","annotation":outline.tolist(),
            "statistics":{"paired_pixels":int(seen.sum()),"original_coverage":share(seen.sum(),scope.sum()),
                          "brighter_pixels":int(up.sum()),"darker_pixels":int(down.sum()),
                          "signed_change":rounded(change[seen].mean(),7) if seen.any() else None},
            "legend":"Compares the measured change at each common original position."}, {
        "main":change,"support":seen,"selection":up,"unusual":down,"uncertain":scope&~seen}
