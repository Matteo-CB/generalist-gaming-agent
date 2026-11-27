"""Bounded visual features from the public observation stream."""
from __future__ import annotations

import io
from collections import deque
from math import hypot

import numpy as np
from PIL import Image, ImageDraw

try:
    import cv2
except ImportError:
    cv2 = None
else:
    cv2.setNumThreads(1)


def image16(jpeg, side=224):
    with Image.open(io.BytesIO(jpeg)) as source:
        source.draft("RGB", (side, side))
        frame = source.convert("RGB")
    frame.thumbnail((side, side), Image.Resampling.BILINEAR)
    return frame


def view16(jpeg, pointer=False, position=None, viewport=(1, 1), *, decision=False, side=None):
    image = image16(jpeg, side or (896 if decision else 448))
    if pointer:
        w, h = image.size
        draw = ImageDraw.Draw(image, "RGBA")
        for i in range(10):
            x, y = i*w//10, i*h//10
            draw.line((x, 0, x, h), fill=(250, 250, 250, 48))
            draw.line((0, y, w, y), fill=(250, 250, 250, 48))
            draw.text((x+2, 1), f"{10*i:02}", fill="white", stroke_width=1, stroke_fill="black")
            draw.text((1, y+2), f"{10*i:02}", fill="white", stroke_width=1, stroke_fill="black")
        if position:
            x, y = position[0]*w/max(1, viewport[0]), position[1]*h/max(1, viewport[1])
            draw.line((x-5, y, x+5, y), fill="white")
            draw.line((x, y-5, x, y+5), fill="white")
    return image


def direction16(keys):
    axes = {
        "arrowup": (0,-1), "arrowdown": (0,1), "arrowleft": (-1,0), "arrowright": (1,0),
        "up": (0,-1), "down": (0,1), "left": (-1,0), "right": (1,0),
        "w": (0,-1), "z": (0,-1), "s": (0,1), "a": (-1,0), "q": (-1,0), "d": (1,0),
    }
    vectors = [axes[k.casefold()] for k in keys if k.casefold() in axes]
    x, y = (sum(axis) for axis in zip(*vectors)) if vectors else (0, 0)
    scale = hypot(x, y)
    return (x/scale, y/scale) if scale else None


def gray16(image):
    if cv2 is not None:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return np.asarray(Image.fromarray(image).convert("L"))


def shift16(before, after):
    """Measure background displacement in 96x64 thumbnail pixels."""
    size = (96, 64)
    a, b = (np.asarray(Image.fromarray(x).resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
            for x in (before, after))
    if min(a.std(), b.std()) < 2:
        return 0., 0., 0.
    fa, fb = np.fft.fft2(a-a.mean()), np.fft.fft2(b-b.mean())
    product = fb*fa.conj()
    response = np.fft.ifft2(product/np.maximum(abs(product), 1e-5)).real
    y, x = np.unravel_index(response.argmax(), response.shape)
    return float(x if x<=48 else x-96), float(y if y<=32 else y-64), float(response[y, x])


def causal_scene16(samples):
    moved, idle, camera = [], [], []
    for before, command, after in samples:
        a, b = gray16(before), gray16(after)
        change = float(np.mean(np.abs(a.astype(np.int16)-b)>18))
        dx, dy, confidence = shift16(a, b)
        if command is None:
            idle.append((change, dx, dy, confidence))
        else:
            moved.append(change)
            if confidence >= .19 and 1 <= hypot(dx, dy) <= 16:
                camera.append((dx*command[0]+dy*command[1])/hypot(dx, dy))
    return {
        "camera_centered": len(camera)>=4 and sum(x<-.65 for x in camera)>=.75*len(camera),
        "is_discrete": bool(len(idle)>=3 and moved and np.median([x[0] for x in idle])<.001
                            and max(moved)>.003),
        "background_drift_downward": bool(len(idle)>=4 and sum(y>=1 and p>=.19 for _,_,y,p in idle)>=.75*len(idle)),
    }


def dhash16(image):
    little = Image.fromarray(image).resize((9,8), Image.Resampling.BILINEAR)
    pixels = np.asarray(little)
    return int.from_bytes(np.packbits(pixels[:,1:] > pixels[:,:-1]).tobytes(), "big")


class Loop16:
    def __init__(self):
        self.samples = deque(maxlen=76)

    def update(self, timestamp, value):
        self.samples.append((timestamp, value))
        while self.samples and timestamp-self.samples[0][0]>10.7:
            self.samples.popleft()
        if len(self.samples)<12 or timestamp-self.samples[0][0]<10:
            return False
        states = []
        for _, state in self.samples:
            if not any((state ^ previous).bit_count()<=3 for previous in states):
                states.append(state)
                if len(states)>4:
                    return False
        return True


class Template16:
    def __init__(self, gray, point, size=24):
        h, w = gray.shape
        x, y = map(round, point)
        side = min(size, h, w)
        l = min(max(0, x-side//2), w-side)
        u = min(max(0, y-side//2), h-side)
        self.patch = np.ascontiguousarray(gray[u:u+side,l:l+side])
        self.point = point
        self.offset = (x-l, y-u)

    def find(self, gray):
        if self.patch.std()<3 or min(self.patch.shape)<8:
            return None
        h, w = gray.shape
        ph, pw = self.patch.shape
        x, y = map(round,self.point)
        left, top = max(0,x-52), max(0,y-52)
        crop = gray[top:min(h,y+53),left:min(w,x+53)]
        if crop.shape[0]<ph or crop.shape[1]<pw:
            return None
        if cv2 is not None:
            heat = cv2.matchTemplate(crop,self.patch,cv2.TM_CCOEFF_NORMED)
            _, confidence, _, (a,b) = cv2.minMaxLoc(heat)
        else:
            patch=self.patch.astype(float)-float(self.patch.mean())
            crop=crop.astype(float)-float(crop.mean())
            transform=np.fft.rfft2(crop)
            padded=np.zeros_like(crop)
            padded[:ph,:pw]=patch
            heat=np.fft.irfft2(transform*np.fft.rfft2(padded).conj(),s=crop.shape)
            def windows(a):
                s=np.pad(a.cumsum(0).cumsum(1),((1,0),(1,0)))
                return s[ph:,pw:]-s[:-ph,pw:]-s[ph:,:-pw]+s[:-ph,:-pw]
            energy=windows(crop*crop)-windows(crop)**2/(ph*pw)
            heat=heat[:energy.shape[0],:energy.shape[1]]/np.sqrt(np.maximum(1e-9,energy*(patch**2).sum()))
            b,a=map(int,np.unravel_index(heat.argmax(),heat.shape))
            confidence=float(heat[b,a])
        if confidence<.55:
            return None
        self.point = (left+a+self.offset[0],top+b+self.offset[1])
        return self.point


class Flow16:
    resolution=(96,64)
    min_area=4

    def __init__(self):
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST) if cv2 is not None else None

    def objects(self, before, after, seconds, avatar=None):
        if before is None or before.shape!=after.shape or self.dis is None or not .01<=seconds<=1.:
            return ()
        h, w = after.shape
        fw,fh=self.resolution
        a,b = (cv2.resize(x,self.resolution,interpolation=cv2.INTER_AREA) for x in (before,after))
        change=cv2.absdiff(a,b)>16
        if not change.any():
            return ()
        vectors = self.dis.calc(a,b,None)
        if change.mean()>.25:
            common=np.median(vectors.reshape(-1,2),axis=0)
            dx,dy=map(round,common)
            vectors-=common
            if abs(dx)<20 and abs(dy)<20:
                change=cv2.absdiff(np.roll(a,(dy,dx),axis=(0,1)),b)>16
        speed = np.linalg.norm(vectors,axis=2)
        mask=cv2.dilate(change.astype(np.uint8),np.ones((3,3),np.uint8))
        count, labels, stats, centres=cv2.connectedComponentsWithStats(mask & (speed>=.8).astype(np.uint8))
        result = []
        for i in sorted(range(1,count),key=lambda i: -stats[i,4])[:8]:
            area = int(stats[i,4])
            if area<self.min_area or area>fw*fh*.26:
                continue
            x, y = centres[i] * (w/fw,h/fh)
            vx, vy = np.median(vectors[labels==i],axis=0) * (w/fw/seconds,h/fh/seconds)
            ttc = 99.
            if avatar is not None:
                dx, dy = avatar[0]-x,avatar[1]-y
                norm = vx*vx+vy*vy
                approach = (dx*vx+dy*vy)/max(.01,norm)
                radius = max(4., (area*w*h/(fw*fh))**.5)
                if approach>=0 and hypot(dx-approach*vx,dy-approach*vy)<=radius:
                    ttc = min(99.,approach)
            result.append((float(x),float(y),float(vx),float(vy),area,float(ttc),
                           float(x+.2*vx),float(y+.2*vy)))
        return tuple(result)
