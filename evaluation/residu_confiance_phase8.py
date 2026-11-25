"""Calibrate a bounded residual on independent levels before enabling it."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.phase8_delais_rgb import Niveaux, episodes, mesurer
from evaluation.phase8_residu_delais import PredicteurResiduel


class PorteResiduelle:
    prediction=True

    def __init__(self, modele, cfg):
        self.modele,self.cfg=modele,cfg
        self.valide=np.zeros((3,3),bool)
        self.utilisations=0
        self.total=0
        self.calibration=[]

    def groupes(self,x):
        etat=self.modele.base(x)
        age=5*x[:,12]+3*x[:,13]
        obstacle_vu=np.any(etat[:,4:6]>.02,axis=1)
        distance=np.linalg.norm(etat[:,4:6]-etat[:,:2],axis=1)
        risque=np.where(obstacle_vu,distance,1.)
        return np.digitize(age,self.cfg["ages"]),np.digitize(risque,self.cfg["risques"])

    def calibrer(self,x,y):
        z=self.modele.lire(x)[1][:,5:]
        base=self.modele.base(x)
        defer=np.abs(base-y).mean(axis=1)-np.abs(z-y).mean(axis=1)
        age,risque=self.groupes(x)
        for i,j in np.ndindex(self.valide.shape):
            sample=defer[(age==i)&(risque==j)]
            moyenne=float(sample.mean()) if len(sample) else None
            # This is a deterministic screening margin. Consecutive frames
            # are dependent; the closed-loop level split supplies confirmation.
            autorise=len(sample)>=self.cfg["min_cellule"] and moyenne>=self.cfg["gain_erreur_min"]
            self.valide[i,j]=autorise
            self.calibration.append({"age":i,"risque":j,"n":len(sample),"delta_erreur":moyenne,"active":bool(autorise)})

    def lire(self,x):
        _,z=self.modele.lire(x)
        marge=np.max(np.abs(z[:,5:]-self.modele.base(x)),axis=1)
        age,risque=self.groupes(x)
        activer=self.valide[age,risque]&(marge<=.12)&(x[:,15]==0)
        self.utilisations+=int(activer.sum())
        self.total+=len(x)
        z[:,5:]=np.where(activer[:,None],z[:,5:],self.modele.base(x))
        return None,z


def apprendre(cfg):
    seed,n=cfg["train"]
    train=Niveaux(np.random.default_rng(seed),n)
    m=PredicteurResiduel()
    rng=np.random.default_rng(seed+11)
    stock=[]
    for i in range(cfg["budget_lots"]):
        inds=rng.choice(n,64,replace=False)
        acteur="extrapolation" if i<3 else "controle_prediction"
        _,traj,_,_=episodes(train,inds,seed+100+i,cfg["tours"],acteur,
                            None if i<3 else m,.35,True)
        x,_,y=(np.concatenate(t) for t in zip(*traj))
        j=rng.choice(len(x),cfg["etiquettes_par_lot"],replace=False)
        stock.append((x[j],y[j]))
        m.apprendre(*(np.concatenate(t) for t in zip(*stock)))
    return m


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sortie",type=Path,required=True)
    a=p.parse_args()
    cfg=json.loads(Path(__file__).with_name("protocole_residu_confiance_phase8.json").read_bytes())
    modele=apprendre(cfg)
    seed,n=cfg["calibration"]
    niveaux=Niveaux(np.random.default_rng(seed),n)
    echantillons=[]
    for j,intensite in enumerate(cfg["intensites"]):
        for acteur,m in (("extrapolation",None),("controle_prediction",modele)):
            _,l,_,_=episodes(niveaux,np.arange(n),seed+j+100,cfg["tours"],acteur,m,
                             enregistrer=True,intensite=intensite)
            echantillons.extend(l)
    x,_,y=(np.concatenate(q) for q in zip(*echantillons))
    porte=PorteResiduelle(modele,cfg)
    porte.calibrer(x,y)
    seed,n=cfg["confirmation"]
    test=Niveaux(np.random.default_rng(seed),n,True)
    c={"niveaux_test":n,"graine":seed,"tours":cfg["tours"],"intensites_test":cfg["intensites"]}
    r=[]
    for i in range(len(cfg["intensites"])):
        porte.total=porte.utilisations=0
        reference=mesurer(c,test,"extrapolation",None,i)
        residu=mesurer(c,test,"controle_prediction",modele,i)
        prudent=mesurer(c,test,"controle_prediction",porte,i)
        r.append({"intensite":cfg["intensites"][i],"reference":reference,"residu":residu,"prudent":prudent,
                  "taux_couverture":porte.utilisations/porte.total})
    rapport={"config":cfg,"calibration":porte.calibration,"resultats":r,"accelere":True}
    a.sortie.write_text(json.dumps(rapport,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
