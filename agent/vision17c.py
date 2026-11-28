"""Phase 17C actor frame, shared thumbnail decoding and guarded template tracking."""
from __future__ import annotations

import io
from math import hypot

from PIL import Image, ImageDraw

from agent.autopilot15 import masque15
from agent.vision16 import Template16, cv2
from agent.vision17 import Template17


LOCAL17C = .55
GLOBAL17C = .72


def decode17c(jpeg):
    """Decode one observation once for the 96 px state measure and the 64x40 action-effect miniature."""
    with Image.open(io.BytesIO(jpeg)) as source:
        source.draft("RGB",(96,96))
        base=source.convert("RGB")
    small=base.copy()
    small.thumbnail((96,96),Image.Resampling.BILINEAR)
    return small,base.convert("L").resize((64,40),Image.Resampling.BOX)


def view17c(jpeg, pointer=False, position=None, viewport=(1,1), side=576):
    """Sharp actor frame. Pointer scenes add the 00..99 grid and an outlined cursor."""
    with Image.open(io.BytesIO(jpeg)) as source:
        image=source.convert("RGB")
    w,h=image.size
    ratio=side/max(w,h)
    if ratio<1:
        image=image.resize((max(1,round(w*ratio)),max(1,round(h*ratio))),Image.Resampling.LANCZOS)
    if not pointer:
        return image
    w,h=image.size
    draw=ImageDraw.Draw(image,"RGBA")
    for i in range(10):
        x,y=round(i*w/10),round(i*h/10)
        draw.line((x,0,x,h-1),fill=(240,247,255,54))
        draw.line((0,y,w-1,y),fill=(240,247,255,54))
        draw.text((min(x+2,w-16),2),f"{10*i:02}",fill="white",stroke_width=1,stroke_fill="black")
        draw.text((2,min(y+2,h-12)),f"{10*i:02}",fill="white",stroke_width=1,stroke_fill="black")
    if position is not None:
        x=round(position[0]*(w-1)/max(1,viewport[0]-1))
        y=round(position[1]*(h-1)/max(1,viewport[1]-1))
        arm=max(8,round(w/72))
        for colour,width in (("black",5),("white",2)):
            draw.line((x-arm,y,x+arm,y),fill=colour,width=width)
            draw.line((x,y-arm,x,y+arm),fill=colour,width=width)
    return image


def cover17c(rgb, cluster, point, radius=12):
    """Share of the tracked cluster colour in a small window around a candidate point."""
    x,y=(int(round(v)) for v in point)
    window=rgb[max(0,y-radius):y+radius+1,max(0,x-radius):x+radius+1]
    return float(masque15(window,cluster).mean()) if window.size else 0.


class Template17C(Template17):
    """Local matches keep the 0.55 gate, a full-frame match needs 0.72, and the caller may veto either one."""
    def __init__(self, gray, point, size=24):
        super().__init__(gray,point,size)
        self.fallback=False

    def find(self, gray, accept=None):
        self.fallback=False
        if cv2 is None:
            previous=self.point
            point=Template16.find(self,gray)
            if point is not None and accept is not None and not accept(point):
                self.point,point=previous,None
            return point
        if not self.usable or any(x<y for x,y in zip(gray.shape,self.patch.shape)):
            return None
        x,y=map(round,self.point)
        left,top=max(0,x-52),max(0,y-52)
        searches=((gray[top:y+53,left:x+53],left,top,LOCAL17C,False),(gray,0,0,GLOBAL17C,True))
        for crop,l,u,gate,wide in searches:
            if any(a<b for a,b in zip(crop.shape,self.patch.shape)):
                continue
            best=(0.,self.point)
            for patch,offset in ((self.patch,self.offset),
                                 (self.mirror,(self.patch.shape[1]-1-self.offset[0],self.offset[1]))):
                _,score,_,(a,b)=cv2.minMaxLoc(cv2.matchTemplate(crop,patch,cv2.TM_CCOEFF_NORMED))
                if score>best[0]:
                    best=(score,(l+a+offset[0],u+b+offset[1]))
            if best[0]>=gate and (accept is None or accept(best[1])):
                self.point,self.fallback=best[1],wide
                return self.point
        return None


def intercept17c(obj, avatar, shape, speed=0., gravity=0.):
    """Predict a pointer target. Rows without a velocity, such as fast_movers, are treated as static."""
    values=tuple(obj)
    if len(values)<2:
        raise ValueError("An object row needs x and y")
    x,y=float(values[0]),float(values[1])
    vx,vy=(float(values[2]),float(values[3])) if len(values)>=6 else (0.,0.)
    h,w=shape
    time=.2 if speed<=0 else min(.8,hypot(x-avatar[0],y-avatar[1])/max(1.,speed))

    def reflect(value, maximum):
        edge=max(1,maximum-1)
        return edge-abs(value%(2*edge)-edge)

    return reflect(x+vx*time,w),reflect(y+vy*time+.5*gravity*time**2,h)
