"""Recheck detector support and exact colour through the portable PNG form."""

from io import BytesIO

import numpy as np
from PIL import Image

from .colour import rgb_lab, rgb_luma
from .frame import from_upload
from .export import capture_uploads
from .store import hash_data
from .values import InputError, rounded, value_range


def _range_change(a,b,scope):
    amount=np.linalg.norm(rgb_lab(a)-rgb_lab(b),axis=-1)
    valid=amount[scope]
    if not len(valid):
        return None,None,None,amount
    x=np.quantile(valid,.95)
    return rounded(valid.mean(),6),rounded(x,6),rounded(valid.max(),6),amount


def transport(frame,params):
    limit=value_range(params.get("delta_limit",.05),"Permitted Lab difference",.0001,35)
    contents=capture_uploads(frame)
    result=from_upload(contents["photo.png"],frame.metadata.payload(),contents["support.png"])
    common=frame.valid & result.valid
    mean,p95,maximum,diff=_range_change(frame.rgb,result.rgb,common)
    dirty=common & (diff>limit)
    introduced=result.valid & ~frame.valid
    lost=frame.valid & ~result.valid
    warnings=[]
    for name,mask in (("image differs beyond margin",dirty),("original mask shrank",lost),("original mask grew",introduced)):
        count=int(mask.sum())
        if count:
            warnings.append({"description":name,"pixels":count})
    return {
        "title":"Portable photo fidelity","statistics":{
            "measured_on_both":int(common.sum()),"sha_members":len(contents),"delta_e_max":maximum,
            "delta_e_mean":mean,"delta_e_p95":p95,"verified":not warnings and bool(common.any()),
        },
        "file_checks":[{"file":name,"bytes":len(data),"sha256":hash_data(data)} for name,data in contents.items()],
        "differences":warnings,
        "legend":"Compares the saved original photo and detector mask to a normal lossless export and decode.",
    }, {"main":np.where(common,diff,np.nan),"support":common,"unusual":dirty,"gaps":lost|introduced}


def contextual_colour_spread(frame,params):
    from .colour import local_average
    from .spatial import read_polygon
    bounds,selected=read_polygon(params.get("points"),frame.shape)
    requested=frame.valid & selected
    values=rgb_lab(frame.rgb)
    lightness=values[...,0]
    chroma = np.hypot(values[...,1],values[...,2])
    scale=value_range(params.get("averaging",3.5),"Local comparison radius",.7,28)
    limit=value_range(params.get("limit",5),"Noticeable colour shift",.05,55)
    mass,supported=local_average(chroma,requested,scale)
    known=requested & supported
    field=np.where(known,chroma-mass,np.nan)
    conspicuous=known & (np.abs(field)>limit)
    count=int(conspicuous.sum())
    return {
         "title":"Local colour variability","annotation":bounds.tolist(),
         "statistics":{"tested_colours":int(known.sum()),"conspicuous_pixels":count,"median_l":rounded(np.median(lightness[known])) if known.any() else None},
         "legend":"Raw Lab chroma minus the support-aware local mean.",
    },{"main":field,"support":known,"unusual":conspicuous}
