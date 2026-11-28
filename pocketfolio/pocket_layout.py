"""Native visual inspection of marked fixture tray pockets and stock pegs."""
from collections import Counter

import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .spatial import image_points,rectangle
from .values import InputError,integer,mapping,sequence


def box_for(frame,options):
    height,width=frame.shape
    ys,xs=rectangle(options.get("points") or [[width*.17,height*.18],[width*.83,height*.80]],frame.shape)
    return [int(xs.start),int(ys.start),int(xs.stop)-1,int(ys.stop)-1]


def box_members(shape,bounds):
    left,top,right,bottom=bounds
    region=np.zeros(shape,dtype=bool)
    region[top:bottom+1,left:right+1]=True
    return region,[[left,top],[right,top],[right,bottom],[left,bottom]]


def validated_bounds(frame,raw):
    left,top,right,bottom=sequence(raw,"Saved tray rectangle",4,4)
    height,width=frame.shape
    left=integer(left,"Original left",0,width-1)
    top=integer(top,"Original top",0,height-1)
    right=integer(right,"Original right",left,width-1)
    bottom=integer(bottom,"Original bottom",top,height-1)
    return [left,top,right,bottom]


def original_grid(current,source):
    if current.shape!=source.shape or current.metadata.orientation!=source.metadata.orientation:
        raise InputError("Use fixed tray photographs on the same native orientation and raster.")
    if abs(current.metadata.mm_per_pixel/source.metadata.mm_per_pixel-1)>.005:
        raise InputError("Use the same original pixel spacing as the saved tray layout.")


def tray_sites(frame,options,bounds):
    left,top,right,bottom=bounds
    width=right-left
    height=bottom-top
    x=[int(round(left+width*i)) for i in (.12,.31,.44,.57,.7,.88)]
    y=[int(round(top+height*i)) for i in (.24,.58,.76)]
    groups=options.get("pockets") or {
        "left":[[x[0],y[1]],[x[0],y[2]]],
        "middle":[[column,y[1]] for column in x[1:5]],
        "right":[[x[5],y[1]],[x[5],y[2]]],
    }
    groups=mapping(groups,"Pocket lists")
    if set(groups)!={"left","middle","right"}:
        raise InputError("Mark left, middle and right receiving pockets.")
    out={name:original_points(frame,groups[name],bounds,"Original receiving pockets",1,12)
         for name in ("left","middle","right")}
    all_pockets=[tuple(point) for coords in out.values() for point in coords]
    if len(set(all_pockets))!=len(all_pockets):
        raise InputError("A marked native pocket cannot belong to two trays.")
    return out,[[column,y[0]] for column in x]


def original_points(frame,raw,bounds,name,minimum=0,maximum=24):
    left,top,right,bottom=bounds
    if minimum==0 and raw==[]:
        return []
    points=np.rint(image_points(raw,frame.shape,name,minimum,maximum)).astype(int).tolist()
    if len({tuple(p) for p in points})!=len(points) or any(not left<=x<=right or not top<=y<=bottom for x,y in points):
        raise InputError("Mark unique native pixels inside the tray rectangle.")
    return points


def point_mark(frame,x,y,separation):
    if not frame.valid[y,x]:
        return {"x":x,"y":y,"original":False,"mark":"unmeasured","rgb":None}
    red,green,blue=map(int,frame.rgb[y,x])
    if red-max(green,blue)>=separation:
        kind="red"
    elif blue-max(red,green)>=separation:
        kind="blue"
    elif green-max(red,blue)>=separation:
        kind="other"
    else:
        kind="empty"
    return {"x":x,"y":y,"original":True,"mark":kind,"rgb":[red,green,blue]}


def read_trays(frame,pockets,separation):
    rows={}
    for name,points in pockets.items():
        stubs=[point_mark(frame,x,y,separation) for x,y in points]
        count=Counter(row["mark"] for row in stubs)
        rows[name]={"pockets":stubs,"red":count["red"],"blue":count["blue"],
                    "other":count["other"],"empty":count["empty"],"unmeasured":count["unmeasured"]}
    return rows


def observation_planes(frame,bounds,points):
    scope,outline=box_members(frame.shape,bounds)
    light,support=luminance_from_frame(frame)
    seen=scope&support
    marks=np.zeros(frame.shape,dtype=bool)
    for x,y in points:
        marks[y,x]=support[y,x]
    count={"window_pixels":int(scope.sum()),"observed_pixels":int(seen.sum()),
           "original_coverage":share(seen.sum(),scope.sum())}
    return outline,count,{"main":np.where(seen,light,np.nan),"support":seen,"selection":marks,"uncertain":scope&~support}


def pocket_ledger(frame,options):
    bounds=box_for(frame,options)
    pockets,default_stock=tray_sites(frame,options,bounds)
    stock=original_points(frame,options.get("stock",default_stock),bounds,"Original stock peg marks")
    separation=integer(options.get("channel_gap",42),"Minimum marker channel difference",1,240)
    trays=read_trays(frame,pockets,separation)
    stock_read=[point_mark(frame,x,y,separation) for x,y in stock]
    empty=sum(item["empty"] for item in trays.values())
    counts=Counter(item["mark"] for item in stock_read)
    outline,support,planes=observation_planes(frame,bounds,stock+[point for tray in pockets.values() for point in tray])
    return {
        "title":"Pocket layout ledger","annotation":outline,"pockets":trays,"stock_pegs":stock_read,
        "statistics":{**support,"measured_empty_pockets":empty,"native_red_stock_pegs":counts["red"],
                      "native_blue_stock_pegs":counts["blue"]},
        "guidance":{"bounds_xyxy":bounds,"grid":list(frame.shape),"orientation":frame.metadata.orientation,
                    "scale_mm":frame.metadata.mm_per_pixel,"pockets":pockets,"stock":stock,"channel_gap":separation},
        "legend":"Reads the actual labelled pegs and empty receiving sockets in one original tray photo.",
    },planes


def receiving_check(current,source,options):
    original_grid(current,source)
    guide=options.get("pocket_finding")
    if guide is None:
        guide=pocket_ledger(source,options)[0]["guidance"]
    if guide.get("grid")!=list(source.shape) or guide.get("orientation")!=source.metadata.orientation:
        raise InputError("Select the original pocket layout used for this tray.")
    bounds=validated_bounds(source,guide["bounds_xyxy"])
    pockets,_=tray_sites(source,guide,bounds)
    separation=integer(guide.get("channel_gap",42),"Saved marker threshold",1,240)
    trays=read_trays(current,pockets,separation)
    outline,support,planes=observation_planes(current,bounds,[point for tray in pockets.values() for point in tray])
    return {
        "title":"Receiving pocket check","annotation":outline,"pockets":trays,
        "statistics":{**support,"red_pins":sum(item["red"] for item in trays.values()),
                      "blue_pins":sum(item["blue"] for item in trays.values()),
                      "occupied_pockets":sum(item["red"]+item["blue"]+item["other"] for item in trays.values()),
                      "unobserved_pockets":sum(item["unmeasured"] for item in trays.values())},
        "legend":"Counts each actual pin at the saved receiving points, with no test between them.",
    },planes


def pocket_profile(frame,options):
    bounds=box_for(frame,options)
    left,top,right,bottom=bounds
    row=integer(options.get("row",int(round((top+bottom)/2))),"Original slot rail row",top,bottom)
    separation=integer(options.get("channel_gap",42),"Minimum marker channel difference",1,240)
    coords=[(x,row) for x in range(left,right+1)]
    reading=[point_mark(frame,x,y,separation) for x,y in coords]
    outline,support,planes=observation_planes(frame,[left,row,right,row],coords)
    return {
        "title":"Native pocket cross-section","annotation":outline,"profile":reading,
        "statistics":{**support,"original_marked_samples":sum(item["mark"] in ("red","blue","other") for item in reading)},
        "legend":"Reports the native mark and raw RGB of each original point on one tray row.",
    },planes
