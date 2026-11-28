"""A field contact sheet and exact replay of stored point observations."""

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .colour import inspect_point
from .render import checker_raw, png_bytes
from .values import InputError, integer


def capture_box(frame, marked, half_size):
    x,y=int(marked["x"]),int(marked["y"])
    half=integer(half_size,"Spot detail width",5,42)
    height,width=frame.shape
    left,right=max(0,x-half),min(width,x+half+1)
    top,bottom=max(0,y-half),min(height,y+half+1)
    photo=frame.rgb[top:bottom,left:right]
    support=frame.valid[top:bottom,left:right]
    return checker_raw(photo,support),(x-left,y-top)


def _caption(row):
    meta=row["observed"]
    value=meta["centre_rgb"]
    return f"RGB {value[0]}, {value[1]}, {value[2]}" if value is not None else "Centre lacks original measurements"


def card(frame, spot, radius, tile_size):
    width,height=tile_size
    sheet=Image.new("RGB",tile_size,(250,248,239))
    draw=ImageDraw.Draw(sheet)
    pixels, local=capture_box(frame,spot,radius)
    native=Image.fromarray(pixels)
    scale=min((width-20)/native.width,(height-89)/native.height)
    expanded=native.resize((max(1,round(native.width*scale)),max(1,round(native.height*scale))),Image.Resampling.NEAREST)
    left=max(10,(width-expanded.width)//2)
    top=38
    sheet.paste(expanded,(left,top))
    cx=left+(local[0]+.5)*scale
    cy=top+(local[1]+.5)*scale
    draw.ellipse([cx-6,cy-6,cx+6,cy+6],outline=(255,232,134),width=2)
    draw.text((10,11),spot["title"][:31],font=ImageFont.load_default(size=17),fill=(20,47,58))
    obs=spot["observed"]
    draw.text((10,height-47),f"Pixel {obs['x']},{obs['y']} | {_caption(spot)}",font=ImageFont.load_default(size=12),fill=(30,59,67))
    draw.text((10,height-27),f"{obs['valid']} of {obs['requested']} measured",font=ImageFont.load_default(size=13),fill=(50,90,89))
    return sheet


def contact_sheet(frame, spots, radius):
    if not spots:
        raise InputError("Save at least one observed image point to produce a contact sheet.")
    chosen=spots[:18]
    width,height=247,196
    columns=min(3,len(chosen))
    rows=math.ceil(len(chosen)/columns)
    sheet=Image.new("RGB",(columns*width+30,rows*height+77),(235,242,237))
    draw=ImageDraw.Draw(sheet)
    draw.text((13,9),"Survey spot observations",font=ImageFont.load_default(size=26),fill=(21,56,62))
    draw.text((13,48),frame.metadata.name[:68],font=ImageFont.load_default(size=15),fill=(41,78,86))
    for i,row in enumerate(chosen):
        item=card(frame,row,radius,(width,height))
        sheet.paste(item,(15+(i%columns)*width,68+(i//columns)*height))
    return png_bytes(np.asarray(sheet))


def replay_spots(frame,items):
    fields=("x","y","aperture_radius","valid","requested","centre_rgb","median_rgb","median_lab","mad_lab")
    replayed=[]
    for entry in items:
        baseline=entry["observed"]
        check=inspect_point(frame,baseline["x"],baseline["y"],baseline["aperture_radius"])
        matched=all(check[k]==baseline[k] for k in fields)
        replayed.append({"id":entry["id"],"title":entry["title"],"matches":matched,
                         "observed_pixels":check["valid"],"source_colour":check["median_rgb"]})
    return {"observations":replayed,"all_match":all(x["matches"] for x in replayed)}
