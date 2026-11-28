"""Trace readably measured survey paths between two marked locations."""

from collections import deque
from math import hypot
import heapq

import numpy as np

from .colour import wavelength_indices
from .spatial import distance_to_invalid, image_points, read_polygon
from .transects import evidence_plane
from .values import InputError, rounded, value_range


def measured_route(weights, active, start, finish, visit_limit=120000):
    rows, cols=active.shape
    frontier=[(0.0,start)]
    cost={start:0.0}
    predecessor={}
    delta=[(dy,dx,hypot(dy,dx)) for dy in (-1,0,1) for dx in (-1,0,1) if dx or dy]
    while frontier:
        score,(y,x)=heapq.heappop(frontier)
        if score>cost.get((y,x),np.inf):
            continue
        if (y,x)==finish:
            result=[finish]
            while result[-1] in predecessor:
                result.append(predecessor[result[-1]])
            return result[::-1],score
        if len(cost)>visit_limit:
            raise InputError("Choose endpoints in a smaller original survey area.")
        for dy,dx,step in delta:
            j,i=y+dy,x+dx
            if not (0<=j<rows and 0<=i<cols and active[j,i]):
                continue
            if dy and dx and not(active[j,x] and active[y,i]):
                continue
            proposed=score+step*(weights[j,i]+weights[y,x])/2
            if proposed>=cost.get((j,i),np.inf):
                continue
            cost[(j,i)] = proposed
            predecessor[(j,i)] = (y,x)
            heapq.heappush(frontier,(proposed,(j,i)))
    return [],None


def route_envelope(active, mark):
    targets=np.zeros_like(active)
    if not active[mark]:
        return targets
    todo=deque([mark])
    targets[mark]=True
    rows,cols=active.shape
    while todo:
        y,x=todo.popleft()
        for j,i in ((y+1,x),(y-1,x),(y,x+1),(y,x-1)):
            if 0<=j<rows and 0<=i<cols and active[j,i] and not targets[j,i]:
                targets[j,i]=True
                todo.append((j,i))
    return targets


def photo_route(frame,params):
    polygon,zone=read_polygon(params.get("points"),frame.shape)
    both=image_points(params.get("markers"),frame.shape,"Survey endpoint",2,2)
    shape=frame.shape
    origin,destination=[
        tuple(np.rint([[v[1],v[0]]]).astype(int).reshape(2).clip([0,0],[shape[0]-1,shape[1]-1])) for v in both
    ]
    if origin==destination:
        raise InputError("Choose two different endpoints for the survey path.")
    cue=evidence_plane(frame)
    slope=value_range(params.get("maximum_blue_trace_cue",.027),"Maximum blue_trace signal",-.9,.9)
    clearance=value_range(params.get("minimum_clearance_mm",.07),"Proposed minimum image clearance",0,150)
    mm=frame.metadata.mm_per_pixel
    covered=zone & frame.valid
    section=covered & (cue<slope)
    margin=distance_to_invalid(section,mm)
    proposed_area=section & (margin>=clearance)
    found=[]
    equivalent=None
    if proposed_area[origin] and proposed_area[destination]:
        weights=1+.25/np.maximum(.03,margin)
        found,equivalent=measured_route(weights,proposed_area,origin,destination)
    linked=route_envelope(proposed_area,origin)
    covered_route=np.zeros(shape,dtype=bool)
    for pixel in found:
        covered_route[pixel]=True
    points=np.array(found,dtype=float).reshape((-1,2))
    distance=float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum()*mm)
    floor=margin[covered_route]
    trace=[[int(x),int(y)] for y,x in found[:1000]]
    return {
        "title":"Continuous sample trace", "annotation":polygon.tolist(), "geometry":trace,
        "statistics":{
            "measured_bare_substrate_pixels":int(section.sum()), "connected_original_pixels":int(linked.sum()),
            "measured_route_available":bool(found),"route_mm":rounded(distance) if found else None,
            "original_margin_mm":rounded(floor.min(),4) if len(floor) else None,
            "cost":rounded(equivalent,4) if equivalent is not None else None,
        },
        "legend":"The measurement proposes a route only in the selected original image. It does not assess the condition of the fixture.",
    }, {"main":np.where(covered,margin,np.nan),"support":covered,"path":covered_route,"gaps":zone & ~frame.valid}


def line_of_sight(frame,params):
    from .spatial import along_line,sample
    marks=image_points(params.get("markers"),frame.shape,"Evidence endpoints",2,2)
    scale=frame.metadata.mm_per_pixel
    pitch=value_range(params.get("pitch_mm",max(scale,.005)),"Station pitch (mm)",.001,20)
    profile=along_line(marks,pitch/scale,frame.metadata.mm_per_pixel)
    width=value_range(params.get("min_clearance_mm",.08),"Station margin (mm)",0,120)
    water=evidence_plane(frame)
    valid=frame.valid & (water<.08)
    margin=distance_to_invalid(valid,scale)
    distance, support=sample(margin,valid,profile.pixels,.98)
    usable=np.isfinite(distance)&(distance>=width)
    rows=[]
    for station,length,observed,clearance in zip(profile.pixels,profile.distances,usable,distance,strict=True):
        rows.append({"position":[rounded(x,3) for x in station],"distance_mm":rounded(length,4),
                     "supported_margin_mm":rounded(clearance,4),"enough_margin":bool(observed)})
    return {
        "title":"Boundary clearance profile","annotation":marks.tolist(),
        "statistics":{"intervals":len(usable),"enough_margin":int(usable.sum()),"need_more_photo_evidence":int((~usable).sum())},
        "stations":rows,
        "legend":"Each station needs measured section-like support around the indicated trail.",
    },{"main":np.where(frame.valid,margin,np.nan),"support":frame.valid}
