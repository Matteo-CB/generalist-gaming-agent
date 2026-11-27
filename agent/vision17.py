"""Bounded motion and spatial primitives over public screenshots."""
from __future__ import annotations

from math import hypot, sqrt

import numpy as np

from agent.vision16 import Flow16, Template16, cv2


class Flow17(Flow16):
    resolution = (160,100)
    min_area = 2


class Template17(Template16):
    def __init__(self, gray, point, size=24):
        super().__init__(gray,point,size)
        self.mirror=np.ascontiguousarray(self.patch[:,::-1])
        self.usable=self.patch.std()>=3 and min(self.patch.shape)>=8

    def find(self, gray):
        if cv2 is None:
            return super().find(gray)
        if not self.usable or any(x<y for x,y in zip(gray.shape,self.patch.shape)):
            return None
        h,w=gray.shape
        x,y=map(round,self.point)
        left,top=max(0,x-52),max(0,y-52)
        for crop,l,u in ((gray[top:y+53,left:x+53],left,top),(gray,0,0)):
            if any(a<b for a,b in zip(crop.shape,self.patch.shape)):
                continue
            best=(0.,self.point)
            for patch,offset in ((self.patch,self.offset),(self.mirror,(self.patch.shape[1]-1-self.offset[0],self.offset[1]))):
                _,score,_,(a,b)=cv2.minMaxLoc(cv2.matchTemplate(crop,patch,cv2.TM_CCOEFF_NORMED))
                if score>best[0]:
                    best=(score,(l+a+offset[0],u+b+offset[1]))
            if best[0]>=.55:
                self.point=best[1]
                return self.point
        return None


def fast_movers17(earlier, before, now):
    """Persistent changes across three grayscale frames, at most six components."""
    if earlier is None or before is None or earlier.shape!=now.shape or before.shape!=now.shape:
        return ()
    if cv2 is not None:
        first=cv2.absdiff(earlier,before)>18
        second=cv2.absdiff(before,now)>18
        if not first.any() or not second.any():
            return ()
        mask=cv2.dilate(first.astype(np.uint8),np.ones((5,5),np.uint8))
        n,_,stats,points=cv2.connectedComponentsWithStats(mask & second.astype(np.uint8))
        order=np.argsort(stats[1:n,4])[-6:][::-1]+1
        return tuple((float(points[i,0]),float(points[i,1]),int(stats[i,4]))
                     for i in order if 2<=stats[i,4]<now.size*.15)
    changed=(np.abs(earlier.astype(np.int16)-before)>18)&(np.abs(before.astype(np.int16)-now)>18)
    y,x=np.nonzero(changed)
    return ((float(x.mean()),float(y.mean()),len(x)),) if 2<=len(x)<now.size*.15 else ()


class HudTrend17:
    def __init__(self):
        self.prior=None
        self.delta=0.
        self.changed=0.

    def observe(self, gray):
        band=max(1,gray.shape[0]//9)
        current=np.concatenate((gray[:band:2,::2],gray[-band::2,::2]))
        if self.prior is not None and current.shape==self.prior.shape:
            self.delta=float(np.mean(np.abs(current.astype(np.int16)-self.prior)>24))
            if .005<=self.delta<=.30:
                self.changed+=self.delta
        self.prior=current
        return self.delta


def intercept17(obj, avatar, shape, speed=0., gravity=0.):
    x,y,vx,vy=map(float,obj[:4])
    h,w=shape
    time=.2 if speed<=0 else min(.8,hypot(x-avatar[0],y-avatar[1])/max(1.,speed))
    def reflect(value, maximum):
        edge=max(1,maximum-1)
        return edge-abs(value%(2*edge)-edge)
    return reflect(x+vx*time,w),reflect(y+vy*time+.5*gravity*time**2,h)


def safe_direction17(avatar, hazards, target, moves):
    """Use directional evidence and local collision pressure to choose legal keys."""
    ax,ay=avatar
    dx,dy=(0.,0.) if target is None else (target[0]-ax,target[1]-ay)
    norm=max(1.,hypot(dx,dy))
    dx,dy=dx/norm,dy/norm
    for hazard in hazards[:8]:
        hx,hy=float(hazard[0]),float(hazard[1])
        x,y=ax-hx,ay-hy
        radius=max(3.,hypot(x,y))
        weight=min(3.,240/radius**2)
        dx+=weight*x/radius
        dy+=weight*y/radius
    if hypot(dx,dy)<.07:
        return "wait"
    vectors=((0,-1),(0,1),(-1,0),(1,0))
    options=[(dx*x+dy*y,key) for (x,y),key in zip(vectors,moves) if key]
    for i in (0,1):
        for j in (2,3):
            if moves[i] and moves[j]:
                options.append(((dy*vectors[i][1]+dx*vectors[j][0])/sqrt(2),moves[i]+"+"+moves[j]))
    if not options:
        return "wait"
    return max(options)[1]

