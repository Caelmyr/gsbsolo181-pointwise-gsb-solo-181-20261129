"""Procedural two-color stock and receiving trays on a fixed bench raster."""
from datetime import datetime,timedelta,timezone

import numpy as np
from PIL import Image,ImageDraw

from .frame import Frame,Scene

WIDTH,HEIGHT=466,288
TRAINING_SOURCE="pocketfolio-craft-fixture-c7-v1"
TRAINING_LABEL="C-7 · Stock and receiving pockets"


def tray_image(index):
    y,x=np.indices((HEIGHT,WIDTH))
    field=(x>=32)&(x<=432)&(y>=38)&(y<=247)
    plate=np.full((HEIGHT,WIDTH,3),[69,67,62],dtype=float)
    jitter=2.7*np.cos(x/24)+3.5*np.sin((x+y)/11)+3*np.cos(y/13)
    plate[field]=[192,184,167]
    plate[field]+=jitter[field,None]
    pocket_y=153
    pockets=[(109,153),(109,183),(173,153),(216,153),(259,153),(302,153),(363,153),(363,183)]
    for cx,cy in pockets:
        hole=(x-cx)**2+(y-cy)**2<14**2
        rim=((x-cx)**2+(y-cy)**2<18**2)&~hole
        plate[hole]=[92,91,85]
        plate[rim]=[140,133,120]
    red=(209,60,50)
    blue=(55,85,212)
    if index in (1,2):
        for (cx,cy),pigment in zip(pockets,[red]*4+[blue]*4,strict=True):
            plate[(x-cx)**2+(y-cy)**2<8**2]=pigment
        plate[(x>=173)&(x<=216)&(abs(y-pocket_y)<=4)]=red
        plate[(x>=259)&(x<=302)&(abs(y-pocket_y)<=4)]=blue
        if index==2:
            plate[(x>=274)&(x<=280)&(abs(y-pocket_y)<=4)]=[91,92,86]
    if index==0:
        for k,cx in enumerate((109,173,216,259,302,363)):
            plate[(x-cx)**2+(y-95)**2<7**2]=red if k<3 else blue
    soot=(x-76)**2+(y-200)**2<83
    plate[soot]=[64,62,57]
    im=Image.fromarray(np.rint(plate.clip(0,255)).astype(np.uint8))
    draw=ImageDraw.Draw(im)
    draw.text((52,49),"C-7 / HAND ASSEMBLY POCKETS",fill=(71,59,48))
    for x0,name in ((95,"LEFT"),(225,"COMMON"),(345,"RIGHT")):
        draw.text((x0,213),name,fill=(86,70,53))
    return np.asarray(im)


def survey_frames():
    time=datetime(2026,11,28,9,0,tzinfo=timezone.utc)
    titles=("C-7 · Stock plan","C-7 · Loaded tray","C-7 · Split clip tray","C-7 · Spare liner")
    output=[]
    for i,title in enumerate(titles):
        mask=np.ones((HEIGHT,WIDTH),dtype=bool)
        if i in (1,2):
            mask[228:231,57+i*13:64+i*13]=False
        meta=Scene.read({"name":title,"captured_at":(time+timedelta(minutes=i*5)).isoformat(),
            "orientation":"upright","light_mode":"reflected","instrument":"C-7 tray bench camera",
            "specimen_kind":"stock-tray" if i==0 else "receiving-tray" if i<3 else "liner-reference",
            "specimen_part":"tray-pockets","mm_per_pixel":.025,
            "notes":"Procedural sample on the same bench raster, with independent original acquisition support."},synthetic=True)
        output.append(Frame(tray_image(i),mask,meta))
    return output
