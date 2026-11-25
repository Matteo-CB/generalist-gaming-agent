"""Anchor delay compensation to linear extrapolation and learn bounded residuals."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.phase8_delais_rgb import Niveaux, episodes, mesurer


class PredicteurResiduel:
    prediction = True

    def __init__(self):
        self.coefficients = np.zeros((54,6),np.float32)

    @staticmethod
    def base(x):
        horizon=x[:,12:13]*5+x[:,13:14]*3
        return np.clip(x[:,:6]+x[:,6:12]*horizon/8,0,1)

    @staticmethod
    def variables(x):
        horizon=(x[:,12:13]*5+x[:,13:14]*3)/6
        return np.column_stack((x,x*horizon,horizon,np.ones(len(x))))

    def apprendre(self,x,futur):
        variables=self.variables(x)
        z=futur-self.base(x)
        # Keep extrapolation as the prior. Weight uncertain old frames more.
        poids=1+.55*x[:,12]+.35*x[:,15]
        w=variables.T*poids
        self.coefficients = np.linalg.solve(w@variables+.6*np.eye(w.shape[0]),w@z)

    def lire(self,x):
        correction=np.clip(self.variables(x)@self.coefficients,-.12,.12)
        futur=np.clip(self.base(x)+correction,0,1)
        return None,np.column_stack((np.zeros((len(x),5)),futur))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sortie",type=Path,required=True)
    a=p.parse_args()
    cfg=json.loads(Path(__file__).with_name("protocole_residu_delais_phase8.json").read_bytes())
    train=Niveaux(np.random.default_rng(cfg["graine_train"]),cfg["train"])
    test=Niveaux(np.random.default_rng(cfg["graine_test"]),cfg["test"],True)
    m=PredicteurResiduel()
    rng=np.random.default_rng(cfg["graine_train"]+1)
    corpus=[]
    for i in range(cfg["lots"]):
        ids=rng.choice(cfg["train"],64,replace=False)
        _,l,_,_=episodes(train,ids,cfg["graine_train"]+56+i,cfg["tours"],
                         "extrapolation" if i<3 else "controle_prediction",
                         None if i<3 else m,.35,True)
        x,_,z=(np.concatenate(t) for t in zip(*l))
        j=rng.choice(len(x),cfg["etiquettes_par_lot"],replace=False)
        corpus.append((x[j],z[j]))
        m.apprendre(*(np.concatenate(t) for t in zip(*corpus)))
    test_cfg={"niveaux_test":cfg["test"],"graine":cfg["graine_test"],"tours":cfg["tours"],"intensites_test":cfg["intensites"]}
    resultats=[{n:mesurer(test_cfg,test,n,acteur,i) for n,acteur in
                (("reflexe",None),("extrapolation",None),("controle_prediction",m))}
               for i in range(len(cfg["intensites"]))]
    rapport={"accelere":True,"protocole":cfg,"etiquettes":len(corpus)*cfg["etiquettes_par_lot"],"resultats":resultats}
    a.sortie.write_text(json.dumps(rapport,indent=2,ensure_ascii=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
