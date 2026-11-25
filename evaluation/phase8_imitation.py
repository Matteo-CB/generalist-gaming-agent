"""Vectorized DAgger pilot with matched labels and closed-loop evaluation."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np

MOTIONS=np.array([-1.,0.,1.])


class Mondes:
    """State abstraction from an ideal tracker. Only public kinematics reach the student."""
    def __init__(self, rng, n, secteur):
        self.genre=rng.integers(0,3,size=n) if secteur=="train" else np.repeat(np.arange(4),n//4)
        self.position=rng.uniform(-.38,.38,n)
        self.but=rng.uniform(-.78,.78,n)
        self.but=np.where(abs(self.but-self.position)<.24,
                          np.where(self.position<0,.60,-.60),self.but)
        self.vitesse=np.zeros(n)
        self.action=np.zeros(n)
        self.controle_avant=np.zeros(n)
        self.accel=rng.uniform(.035,.065,n) if secteur=="train" else rng.uniform(.05,.085,n)
        self.persistance=np.take([.0,.72,.61,.79],self.genre)
        self.pente=np.where(self.genre==3,rng.choice([-1.,1.],n)*.014,0.)
        self.retard=self.genre==2
        self.termine=np.zeros(n,dtype=bool)
        self.reussite=np.zeros(n,dtype=bool)
        self.erreur_min=np.abs(self.but-self.position)
        self.entree_prec=np.zeros(n)
        self.progres_prec=np.zeros(n)
        self.debut=self.position.copy()

    def entree(self):
        return np.column_stack((self.but-self.position,self.position,3*self.vitesse,
                                self.action,self.controle_avant,self.entree_prec,3*self.progres_prec))

    def enseignant(self):
        a=MOTIONS[None,:]
        p=np.repeat(self.position[:,None],3,axis=1)
        v=np.repeat(self.vitesse[:,None],3,axis=1)
        risque=np.zeros_like(p)
        cout=np.full_like(p,np.inf)
        avant=self.action[:,None]
        for instant in range(4):
            commande=np.where(self.retard[:,None],avant,a)
            v=np.clip(self.persistance[:,None]*v+self.accel[:,None]*commande+self.pente[:,None],-.28,.28)
            p=p+v
            risque+=np.maximum(0.,abs(p)-.88)
            cout=np.minimum(cout,np.abs(self.but[:,None]-p)+6*risque+.08*np.abs(v)+.002*instant)
            avant=a
        return np.argmin(cout,axis=1)

    def avancer(self, indice):
        a=MOTIONS[indice]
        commande=np.where(self.retard,self.action,a)
        self.entree_prec,self.controle_avant=self.controle_avant.copy(),self.action.copy()
        self.progres_prec=self.vitesse.copy()
        v=np.clip(self.persistance*self.vitesse+self.accel*commande+self.pente,-.28,.28)
        self.position=np.where(self.termine,self.position,self.position+v)
        self.vitesse=np.where(self.termine,0.,v)
        delta=abs(self.but-self.position)
        self.erreur_min=np.minimum(self.erreur_min,delta)
        self.reussite|=(~self.termine)&(delta<.055)
        self.termine|=self.reussite|(abs(self.position)>1.)
        self.action=a


class Eleve:
    def __init__(self,rng):
        self.w=rng.normal(0.,.23,(7,24)); self.b=np.zeros(24)
        self.v=rng.normal(0.,.23,(24,3)); self.c=np.zeros(3)

    def choisir(self,x):
        return np.argmax(np.tanh(x@self.w+self.b)@self.v+self.c,axis=1)

    def apprendre(self,x,y):
        h=np.tanh(x@self.w+self.b)
        z=h@self.v+self.c
        e=np.exp(z-z.max(axis=1,keepdims=True))
        e/=e.sum(axis=1,keepdims=True)
        e[np.arange(len(y)),y]-=1
        e*=.07/len(y)
        d=(e@self.v.T)*(1-h*h)
        self.c-=e.sum(axis=0)
        self.v-=h.T@e
        self.b-=d.sum(axis=0)
        self.w-=x.T@d


def entrainer(dagger):
    rng=np.random.default_rng(8001)
    eleve=Eleve(np.random.default_rng(8013))
    xs,ys=[],[]
    for r in range(4):
        batch=Mondes(rng,256,"train")
        beta=(.15 if r>=2 else .4) if dagger and r else 1.
        for _ in range(30):
            x=batch.entree()
            y=batch.enseignant()
            xs.append(x); ys.append(y)
            action=np.where(rng.random(256)<beta,y,eleve.choisir(x))
            batch.avancer(action)
        T,Y=np.concatenate(xs),np.concatenate(ys)
        for _ in range(170):
            i=rng.integers(0,len(T),256)
            eleve.apprendre(T[i],Y[i])
    return eleve


def tester(c):
    b=Mondes(np.random.default_rng(8123),320,"confirmation")
    for _ in range(70):
        a=b.enseignant() if c is None else c.choisir(b.entree())
        b.avancer(a)
    return {str(i):{"succes":int(b.reussite[b.genre==i].sum()),
                     "episodes":int((b.genre==i).sum()),
                     "erreur_mediane":float(np.median(b.erreur_min[b.genre==i]))} for i in range(4)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sortie",type=Path,required=True)
    a=p.parse_args()
    v={"mode":"etats cinematiques observes, mode accelere","labels_par_eleve":30720,"mises_a_jour":680,
       "contextes_paralleles":256,"familles":["direct","inertie","retard","pente_non_vue"],
       "imitation":tester(entrainer(False)),"dagger":tester(entrainer(True)),"enseignant":tester(None)}
    a.sortie.write_text(json.dumps(v,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    print(v)

if __name__=="__main__":
    main()
