"""Private real-time GPU comparison using the complete actors and original games."""
from collections import Counter
import io
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter,sleep

from PIL import Image, ImageDraw, ImageFont
import torch


BRIEFS={
    "passages":("Avoid obstacles, hold altitude against gravity, and fly through shifting openings.",
                "ACTION SPACE (ONLY LEGAL ACTIONS):\n- Space: Flap upward\n- Wait: Fall under gravity"),
    "revelation":("Reveal safe cells without hitting hidden hazards. Digits give the number of neighbouring hazards.",
                  "Left click to reveal a cell. Right click to flag a hazard."),
    "collecte":("Collect targets on the grid. The body grows; avoid the edges and your own tail.",
                "ACTION SPACE (ONLY LEGAL ACTIONS):\n- Arrow Left: Move left\n- Arrow Right: Move right\n- Arrow Up: Move up\n- Arrow Down: Move down"),
    "suivi":("Follow the moving dotted target, using light directional corrections. Maximize time on target.",
             "Use the left and right arrow keys."),
}
W,H=640,380
CLES={"ArrowLeft":(-1,0),"ArrowRight":(1,0),"ArrowUp":(0,-1),"ArrowDown":(0,1)}
DT=.14


class JeuOriginal:
    def __init__(self,mode,graine):
        self.mode=mode
        self.rng=Random(graine)
        self.temps=0
        self.plie=False
        self.score=0
        self.vitesse=0.
        self.y=174.
        self.x=320.
        self.obstacles=[[450+i*220,self.rng.randint(135,220)] for i in range(6)]
        self.indice=0
        self.corps=[(3,5),(2,5),(1,5)]
        self.direction=(1,0)
        self.fruit=(8,5)
        self.connues=set()
        self.dangers=set(self.rng.sample([(i,j) for i in range(9) for j in range(8) if i+j>2],12))
        self.fin=False

    def voisins(self,p):
        return [(i,j) for i in range(max(0,p[0]-1),min(9,p[0]+2))
                for j in range(max(0,p[1]-1),min(8,p[1]+2)) if (i,j)!=p]

    def avancer(self,keys,click,dt):
        if self.fin:
            return
        self.temps+=1
        if self.mode=="passages":
            if "Space" in keys:
                self.vitesse=-132.
                self.plie=True
            if not self.plie:
                return
            self.vitesse+=330*dt
            self.y+=self.vitesse*dt
            for obstacle in self.obstacles:
                avant=obstacle[0]
                obstacle[0]-=72*dt
                x,y=obstacle
                if x<73 and x+14>45 and abs(self.y-y)>43:
                    self.fin=True
                if x<=45<avant and not self.fin:
                    self.score+=1
            self.fin|=not 70<self.y<305
        elif self.mode=="revelation" and click:
            a,b=click
            i,j=(a-210)//25,(b-73)//25
            if not (0<=i<9 and 0<=j<8) or (i,j) in self.connues:
                return
            if (i,j) in self.dangers:
                self.fin=True
                return
            file=[(i,j)]
            for p in file:
                if p in self.connues:
                    continue
                self.connues.add(p)
                if not set(self.voisins(p))&self.dangers:
                    file.extend(k for k in self.voisins(p) if k not in self.connues)
            self.score=len(self.connues)
        elif self.mode=="collecte":
            for k in keys:
                d=CLES.get(k)
                if d and d!=tuple(-n for n in self.direction):
                    self.direction=d
            if not (keys or self.plie):
                return
            self.plie=True
            x,y=(a+b for a,b in zip(self.corps[0],self.direction))
            p=x,y
            if not 0<=x<13 or not 0<=y<11 or p in self.corps[:-1]:
                self.fin=True
                return
            self.corps.insert(0,p)
            if p==self.fruit:
                self.score+=1
                self.fruit=self.rng.choice([(a,b) for a in range(13) for b in range(11) if (a,b) not in self.corps])
            else:
                self.corps.pop()
        elif self.mode=="suivi":
            for k in keys:
                self.x=min(W-38,max(38,self.x+8*CLES.get(k,(0,0))[0]))
            cible=100+((11*self.temps)%870)
            cible=cible if cible<535 else 1070-cible
            self.score+=abs(self.x-cible)<41

    def image(self):
        im=Image.new("RGB",(W,H),"#f6f6f4")
        d=ImageDraw.Draw(im)
        if self.mode=="passages":
            d.rectangle((0,0,W,312),fill=(72,184,207))
            d.rectangle((0,0,W,66),fill=(46,83,83))
            d.rectangle((0,313,W,H),fill=(106,120,53))
            for x,y in self.obstacles:
                d.rectangle((x,67,x+15,y-46),fill=(127,183,59))
                d.rectangle((x,y+46,x+15,312),fill=(127,183,59))
            d.ellipse((48,self.y-6,61,self.y+6),fill=(245,118,24))
        elif self.mode=="revelation":
            for j in range(8):
                for i in range(9):
                    x,y=210+25*i,73+25*j
                    d.rectangle((x,y,x+24,y+24),fill=(192,192,192))
                    if (i,j) not in self.connues:
                        d.line((x,y,x+24,y),fill=(247,247,247),width=2)
                        d.line((x,y,x,y+24),fill=(237,237,237),width=2)
                        d.line((x,y+24,x+24,y+24,x+24,y),fill=(102,102,102),width=2)
                    else:
                        d.line((x,y,x+24,y),fill=(148,148,148))
                        n=len(set(self.voisins((i,j)))&self.dangers)
                        if n:
                            couleurs={1:(12,41,220),2:(15,142,25),3:(210,30,25)}
                            d.text((x+8,y+4),str(n),fill=couleurs.get(n,(58,53,45)),font=ImageFont.load_default(size=16))
        elif self.mode=="collecte":
            for j in range(11):
                for i in range(13):
                    x,y=125+25*i,52+25*j
                    d.rectangle((x,y,x+24,y+24),fill=((171,215,79),(157,203,69))[(i+j)%2])
            for i,j in self.corps:
                x,y=125+25*i,52+25*j
                d.rounded_rectangle((x+4,y+4,x+20,y+20),radius=4,fill=(58,99,221))
            i,j=self.corps[0]
            x,y=125+25*i,52+25*j
            d.ellipse((x+12,y+8,x+18,y+13),fill=(241,242,245))
            x,y=self.fruit
            x,y=125+25*x,52+25*y
            d.ellipse((x+5,y+5,x+19,y+19),fill=(241,96,40))
        else:
            cible=100+((11*self.temps)%870)
            cible=cible if cible<535 else 1070-cible
            d.ellipse((cible-28,160,cible+28,216),outline=(65,135,75),width=4)
            d.ellipse((self.x-11,178,self.x+11,200),fill=(51,84,198))
        f=io.BytesIO()
        im.save(f,format="JPEG",quality=90)
        return f.getvalue()


def traduire(a):
    if a.tool in {"press_key","hold_keys"}:
        return a.params.get("keys",[a.params.get("key")]),None
    if a.tool=="click" and a.params.get("button","left")=="left":
        return (), (a.params["x"],a.params["y"])
    if a.tool=="sequence":
        steps=a.params.get("steps",[])
        if steps:
            s=next((p for p in steps if p.get("duration_ms",0)>0),{})
            click=(s["x"],s["y"]) if s.get("buttons")==["left"] and "x" in s and "y" in s else None
            return s.get("keys",()),click
    return (),None


class CoachMesure(CoachVisuel):
    def __init__(self,chemin):
        super().__init__(chemin)
        self.appels=[]

    def __call__(self,*args):
        t=perf_counter()
        plan=super().__call__(*args)
        self.appels.append({"ms":1000*(perf_counter()-t),"plan":bool(plan)})
        return plan


def main_gpu():
    coach=CoachMesure(Path(os.environ["GGA_MODELE"]))
    ref=lambda:AgentPhase6(coach=coach,vision_reactive=True,navigation_visuelle=True)
    Mini=phase8_minimale(AgentPhase6)
    Expert=capacites_phase8(Mini)
    acteurs={"champion":ref,"minimal":lambda:Mini(coach=coach,vision_reactive=True,navigation_visuelle=True),
             "expert":lambda:Expert(coach=coach,vision_reactive=True,navigation_visuelle=True)}
    sortie=Path("/kaggle/working/phase8-capacites-gpu.json")
    preuves={"device":torch.cuda.get_device_name(0),"mode":"boucle murale, simulateur original",
             "cadence_s":DT,"max_slots":45,"graines":[19931,19937],"episodes":[]}
    for i,mode in enumerate(BRIEFS):
        for j,graine in enumerate(preuves["graines"]):
            ordre=list(acteurs)
            k=(i+j)%len(ordre)
            for nom in ordre[k:]+ordre[:k]:
                g=JeuOriginal(mode,graine)
                a=acteurs[nom]()
                depart=perf_counter()
                appels=len(coach.appels)
                phases,retard=Counter(),0
                lat=[]
                ack={}
                for tour in range(preuves["max_slots"]):
                    if perf_counter()>depart+(tour+1)*DT:
                        retard+=1
                        g.avancer((),None,DT)
                        continue
                    avant=perf_counter()
                    description,controles=BRIEFS[mode]
                    obs=Observation(g.image(),tour*DT,last_action=ack,info={"width":W,"height":H,
                                    "controls":controles,"description":description})
                    acte=a.step(obs,[])
                    cle,clic=traduire(acte)
                    phases[acte.meta.get("phase",acte.tool)]+=1
                    ack={"ok":True,"tool":acte.tool}
                    g.avancer(cle,clic,DT)
                    lat.append(1000*(perf_counter()-avant))
                    if g.fin:
                        break
                    sleep(max(0.,depart+(tour+1)*DT-perf_counter()))
                a.executant.shutdown(wait=True,cancel_futures=True)
                preuves["episodes"].append({"mode":mode,"graine":graine,"acteur":nom,"score":g.score,
                    "phases":dict(phases),"retard":retard,"gemma":coach.appels[appels:],
                    "latence_ms":lat,"arrete":g.fin})
                preuves["pic_vram_gio"]=torch.cuda.max_memory_reserved()/1024**3
                sortie.write_text(json.dumps(preuves,indent=2,ensure_ascii=False)+"\n")
                print(mode,graine,nom,g.score,flush=True)


main_gpu()
