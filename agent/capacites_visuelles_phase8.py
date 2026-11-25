"""Visual skills gated by the public mechanics and by evidence in the frame."""
from __future__ import annotations

from collections import deque
import re

import numpy as np

from agent.commandes_phase7 import capacites_publiques
from agent.protocole import Action
from agent.vision_locale import _miniature_rgb

PAS = ((1,0,"ArrowRight"),(0,1,"ArrowDown"),(-1,0,"ArrowLeft"),(0,-1,"ArrowUp"))


def profil_mecanique(info):
    controles=str(info.get("controls",""))
    brief=str(info.get("description",""))+" "+controles
    if re.search(r"\bclick\b",controles,re.I) and re.search(r"\b(?:reveal|uncover)\b",brief,re.I):
        if re.search(r"\b(?:cells?|tiles?|grid)\b",brief,re.I):
            return "reveler",None
    profil=capacites_publiques(controles)
    if len(profil.touches)==1 and profil.saut and re.search(r"\b(?:gravity|flap)\b",brief,re.I):
        return "impulsion",profil.saut
    if len(profil.directions)==4 and re.search(r"\b(?:collect|eat|pickup|pick up)\b",brief,re.I):
        if re.search(r"\b(?:grows?|grow|body|tail|grid)\b",brief,re.I):
            return "collecte",None
    return None,None


def composantes_1d(actifs):
    positions=np.flatnonzero(actifs)
    return [g for g in np.split(positions,np.flatnonzero(np.diff(positions)>1)+1) if len(g)]


def rectangle(m):
    y,x=np.where(m)
    if not len(x):
        return None
    return x.min(),y.min(),x.max()+1,y.max()+1


def bassin(a):
    r,g,b=a.astype(np.int16).transpose(2,0,1)
    fond=(g>=125)&(r>93)&(g-r>=14)&(r-b>=30)
    premier=rectangle(fond)
    if premier is None:
        return None
    x,y,u,v=premier
    if (u-x)*(v-y)<.12*r.size or min(u-x,v-y)<45:
        return None
    rx=np.where(fond.sum(axis=0)>(v-y)*.58)[0]
    ry=np.where(fond.sum(axis=1)>(u-x)*.58)[0]
    if not len(rx) or not len(ry):
        return None
    return rx[0],ry[0],rx[-1]+1,ry[-1]+1


def periode(signal, bas=5, haut=40):
    b=np.asarray(signal,dtype=float)
    if len(b)<4*bas:
        return None
    b-=b.mean()
    c=[float(np.dot(b[:-k],b[k:])/(len(b)-k)) for k in range(bas,min(haut,len(b)//5)+1)]
    if not c or max(c)<=0:
        return None
    pics=[i for i in range(1,len(c)-1) if c[i]>=max(c[i-1],c[i+1]) and c[i]>.48*max(c)]
    return (pics[0] if pics else int(np.argmax(c)))+bas


def chemin_collecte(tete,fruit,obstacles,nx,ny,derniere):
    def voisins(a):
        for dx,dy,cle in PAS:
            b=a[0]+dx,a[1]+dy
            if 0<=b[0]<nx and 0<=b[1]<ny and b not in obstacles:
                yield b,cle
    visite={tete}
    file=deque()
    for b,cle in voisins(tete):
        if derniere and (b[0]-tete[0],b[1]-tete[1])==(-derniere[0],-derniere[1]):
            continue
        visite.add(b)
        file.append((b,cle))
    repli=None
    while file:
        a,cle=file.popleft()
        repli=cle if repli is None else repli
        if a==fruit:
            return cle
        for b,_ in voisins(a):
            if b not in visite:
                visite.add(b)
                file.append((b,cle))
    return repli


class CollecteVisuelle:
    def __init__(self):
        self.precedente=None
        self.orientation=None

    def proposer(self,a):
        cadre=bassin(a)
        if cadre is None:
            return None
        x,y,u,v=cadre
        zone=a[y:v,x:u].astype(np.int16)
        h,w=zone.shape[:2]
        r,g,b=zone.transpose(2,0,1)
        corps=(b>r+35)&(b>g+23)
        c=rectangle(corps)
        if c is None or corps.sum()<14:
            return None
        cible=(r>g+37)&(g>b+10)&(r>145)
        f=rectangle(cible)
        if f is None or cible.sum()<10:
            return None
        derive_x=np.median(np.abs(np.diff(g,axis=1)),axis=0)
        derive_y=np.median(np.abs(np.diff(g,axis=0)),axis=1)
        px=periode(derive_x,6,25)
        py=periode(derive_y,6,25)
        if not px or not py or not .7<px/py<1.4:
            return None
        nx,ny=round(w/px),round(h/py)
        if min(nx,ny)<5:
            return None
        px,py=w/nx,h/ny
        def cellule(xx,yy):
            return min(nx-1,int(xx/px)),min(ny-1,int(yy/py))
        cx,cy,cu,cv=c
        iris=(np.min(zone,axis=2)>186)&(np.ptp(zone,axis=2)<34)
        _,ix=np.where(iris[cy:cv,cx:cu])
        iy,_=np.where(iris[cy:cv,cx:cu])
        if len(ix)<2:
            return None
        tete=cellule(cx+float(np.median(ix)),cy+float(np.median(iy)))
        fruit=cellule((f[0]+f[2])/2,(f[1]+f[3])/2)
        if self.precedente is not None and tete!=self.precedente:
            delta=tete[0]-self.precedente[0],tete[1]-self.precedente[1]
            if sum(abs(v) for v in delta)<=2 and (delta[0]==0 or delta[1]==0):
                self.orientation=tuple(int(np.sign(v)) for v in delta)
            else:
                self.orientation=None
        self.precedente=tete
        if self.orientation is None and cu-cx>cv-cy:
            self.orientation=(1,0) if tete[0]>=(cx+cu)//(2*px) else (-1,0)
        occupations={(i,j) for j in range(ny) for i in range(nx)
                     if corps[round((j+.5)*py),round((i+.5)*px)]}
        cle=chemin_collecte(tete,fruit,occupations-{tete},nx,ny,self.orientation)
        return Action("press_key",{"key":cle,"hold_ms":50},{"phase":"collecte_visuelle"}) if cle else None


class ImpulsionVisuelle:
    def __init__(self):
        self.position=None
        self.derniere_impulsion=-10.

    @staticmethod
    def prevoir(y,vitesse,h,t):
        return y+max(-.22*h,min(.34*h,vitesse))*.10

    def proposer(self,a,t,cle):
        r,g,b=a.astype(np.int16).transpose(2,0,1)
        h,w=r.shape
        fond=(b>=g-4)&(g>=r+48)
        lignes=np.where(fond.sum(axis=1)>.48*w)[0]
        if len(lignes)<.32*h:
            return None
        haut=int(lignes[0]+.08*h) if lignes[0]<.1*h else int(lignes[0])
        bas=int(lignes[-1])
        if bas-haut<.24*h:
            return None
        chaud=(r>135)&(r-g>32)
        zone=chaud[max(haut,round(.26*h)):min(h,bas+round(.10*h)),:round(.13*w)]
        colonnes=composantes_1d(zone.any(axis=0))
        if not colonnes:
            return None
        p=next((c for c in colonnes if len(c)>=2 and zone[:,c].sum()>=4),None)
        if p is None:
            return None
        ys,_=np.where(zone[:,p])
        y=float(np.median(ys))+max(haut,round(.26*h))
        x=float(np.median(p))
        t0,y0=self.position or (t,y)
        vitesse=(y-y0)/max(.06,t-t0) if t-t0<.55 else 0.
        self.position=t,y
        masque=(g>100)&(g-r>8)&(r-b>20)
        interieur=masque[max(haut,round(.23*h)):bas,:]
        obstacles=np.flatnonzero(interieur.sum(axis=0)>(bas-haut)*.32)
        obstacles=obstacles[(obstacles>x+.04*w)&(obstacles<x+.57*w)]
        cible=.46*h
        if len(obstacles):
            xx=int(obstacles[0]+1)
            bandes=composantes_1d(~interieur[:,xx])
            espaces=[f for f in bandes if .08*h<len(f)<.32*h]
            if espaces:
                cible=max(haut,round(.23*h))+float(np.median(max(espaces,key=len)))
        epsilon=max(2.,.023*h)
        predit=self.prevoir(y,vitesse,h,t)
        if self.derniere_impulsion<0 or t-self.derniere_impulsion>=.13 and (
                predit>cible+epsilon and vitesse>-.05*h or y>min(bas+.015*h,cible+.14*h)):
            self.derniere_impulsion=t
            return Action("press_key",{"key":cle,"hold_ms":37},{"phase":"impulsion_visuelle"})
        return Action("wait",{},{"phase":"impulsion_attente"})


def grille_lignes(profil):
    pics=composantes_1d(profil>.37)
    positions=[float(np.median(p)) for p in pics]
    meilleur=[]
    for i,a in enumerate(positions):
        for b in positions[i+1:]:
            pas=b-a
            if not 5<=pas<=54:
                continue
            chaine=[a,b]
            for suivant in positions:
                if abs(suivant-(chaine[-1]+pas))<=max(2.3,pas*.12):
                    chaine.append(suivant)
            if len(chaine)>len(meilleur):
                meilleur=chaine
    return np.array(meilleur) if len(meilleur)>=6 else None


def detecter_grille(a):
    gris=a.astype(np.int16)
    lo,hi=np.min(gris,axis=2),np.max(gris,axis=2)
    rect=rectangle((hi-lo<17)&(lo>89)&(hi<227))
    if rect is None:
        return None
    x,y,u,v=rect
    if (u-x)*(v-y)>.55*hi.size or min(u-x,v-y)<33:
        return None
    scene=gris[y:v,x:u].mean(axis=2)
    x_lignes=grille_lignes((np.abs(np.diff(scene,axis=1))>15).mean(axis=0))
    y_lignes=grille_lignes((np.abs(np.diff(scene,axis=0))>15).mean(axis=1))
    if x_lignes is None or y_lignes is None:
        return None
    px,py=np.median(np.diff(x_lignes)),np.median(np.diff(y_lignes))
    if not .77<px/py<1.3:
        return None
    xx=(x_lignes[:-1]+x_lignes[1:])*.5+x+1
    yy=(y_lignes[:-1]+y_lignes[1:])*.5+y+1
    return tuple(map(int,xx)),tuple(map(int,yy)),int(min(px,py)*.44)


def voisinage(cellule, plateau):
    i,j=cellule
    return {(x,y) for x in range(i-1,i+2) for y in range(j-1,j+2) if (x,y)!=cellule and (x,y) in plateau}


def analyser_contraintes(plateau):
    """Return certified safe/occupied cells through local cardinality and subset differences."""
    inconnues={p for p,v in plateau.items() if v is None}
    ensembles={}
    for p,num in plateau.items():
        if num is None or num<0:
            continue
        v=voisinage(p,plateau)
        contraintes=frozenset(v & inconnues)
        reste=num-sum(plateau[k]==-1 for k in v)
        if 0<=reste<=len(contraintes) and contraintes:
            ensembles[contraintes]=reste
    derives=dict(ensembles)
    for a,va in ensembles.items():
        for b,vb in ensembles.items():
            if a < b and 0<=vb-va<=len(b-a):
                derives[b-a]=vb-va
    sures={p for z,n in derives.items() if n==0 for p in z}
    occupees={p for z,n in derives.items() if n==len(z) for p in z}
    return sures-occupees,occupees-sures,derives


class GrilleRevelation:
    def __init__(self):
        self.grille=None
        self.reference={}
        self.essais=set()
        self.deductions=set()

    def marquer(self,plateau,murs,info):
        return None

    @staticmethod
    def clic(i,j,xx,yy,a,info,bouton,mode):
        largeur=int(info.get("width",a.shape[1]))
        hauteur=int(info.get("height",a.shape[0]))
        x=round(xx[i]*largeur/a.shape[1])
        y=round(yy[j]*hauteur/a.shape[0])
        return Action("click",{"x":x,"y":y,"button":bouton},{"phase":mode})

    def proposer(self,a,info):
        if self.grille is None:
            self.grille=detecter_grille(a)
        if self.grille is None:
            return None
        xx,yy,r=self.grille
        if not r or len(xx)*len(yy)>300:
            return None
        plateau={}
        for j,y in enumerate(yy):
            for i,x in enumerate(xx):
                p=i,j
                region=a[y-r:y+r+1,x-r:x+r+1].astype(np.int16)
                if region.shape[:2]!=(2*r+1,2*r+1):
                    return None
                contour=np.array([region[0].mean(),region[-1].mean(),region[:,0].mean(),region[:,-1].mean()])
                if p not in self.reference:
                    self.reference[p]=contour
                ecart=np.abs(contour-self.reference[p]).max()
                rr,gg,bb=region[1:-1,1:-1].transpose(2,0,1)
                couleurs=((bb>rr+40)&(bb>gg+35), (gg>rr+37)&(gg>bb+25), (rr>gg+44)&(rr>bb+44))
                lectures=[(int(c.sum()),n) for n,c in enumerate(couleurs,1)]
                nombre,indice=max(lectures)
                if p in self.deductions:
                    plateau[p]=-1
                elif nombre>=max(3,r//2):
                    plateau[p]=indice
                elif ecart>13 and p in self.essais or ecart>24:
                    plateau[p]=0 if np.ptp(region[2:-2,2:-2].mean(axis=2))<45 else -2
                else:
                    plateau[p]=None
        sures,murs,contraintes=analyser_contraintes(plateau)
        cible=self.marquer(plateau,murs,info)
        self.deductions.update(murs)
        if cible is not None:
            i,j=cible
            return self.clic(i,j,xx,yy,a,info,"right","blocage_deduit")
        choix=sures-self.essais
        mode="cellule_deduite"
        if not choix:
            choix={p for p,v in plateau.items() if v is None and p not in self.essais and p not in murs}
            mode="cellule_exploree"
        if not choix:
            return Action("wait",{},{"phase":"grille_sans_proposition"})
        def risque(p):
            taux=[n/len(z) for z,n in contraintes.items() if p in z]
            dist=min(p[0],len(xx)-1-p[0])+min(p[1],len(yy)-1-p[1])
            return (max(taux) if taux else .26,dist,p)
        i,j=p=min(choix,key=risque)
        self.essais.add(p)
        return self.clic(i,j,xx,yy,a,info,"left",mode)


def capacites_phase8(base, *, fonctions=("reveler","collecte","impulsion"),
                     fabrique_impulsion=ImpulsionVisuelle, fabrique_revelation=GrilleRevelation):
    class CandidatCapacites(base):
        def reinitialiser_vision(self):
            super().reinitialiser_vision()
            self.competences_nouvelles={"reveler":fabrique_revelation(),"collecte":CollecteVisuelle(),
                                       "impulsion":fabrique_impulsion()}

        def _choisir_action(self,obs,outils_disponibles,doit_demarrer):
            if obs.program_left_s<=0:
                mode,cle=profil_mecanique(obs.info)
                requis="click" if mode=="reveler" else "press_key"
                if mode in fonctions and requis in outils_disponibles and "wait" in outils_disponibles:
                    taille=720 if mode=="reveler" else 416
                    image=_miniature_rgb(obs.image,taille)
                    if image is not None:
                        expert=self.competences_nouvelles[mode]
                        if doit_demarrer:
                            expert=type(expert)()
                            self.competences_nouvelles[mode]=expert
                        if mode=="reveler":
                            choix=expert.proposer(image,obs.info)
                        elif mode=="impulsion":
                            choix=expert.proposer(image,obs.elapsed_s,cle)
                        else:
                            choix=expert.proposer(image)
                        if choix is not None:
                            return choix
            return super()._choisir_action(obs,outils_disponibles,doit_demarrer)
    return CandidatCapacites
