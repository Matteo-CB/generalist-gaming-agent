"""Closed-loop delayed control pilot with RGB, DAgger and prioritized level replay."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ACTIONS = np.array([[0,0],[-1,0],[1,0],[0,-1],[0,1]], np.float32)
FAMILLES = ("position", "interception", "evitement", "impulsion_reservee")
W, H = 32, 24
GX, GY = np.meshgrid(np.arange(W), np.arange(H))
DELAI = 4


def masque_rebond(position):
    return np.where(position>1,2-position,np.where(position<0,-position,position))


class Niveaux:
    def __init__(self, rng, n, test=False):
        self.famille=np.arange(n) % (4 if test else 3)
        self.persistance=rng.uniform(.07,.67,(n,1))
        self.acceleration=rng.uniform(.032,.082,(n,1))
        self.forces=rng.uniform(-.010,.010,(n,2))
        self.position=rng.uniform(.10,.90,(n,2))
        self.cible=rng.uniform(.13,.87,(n,2))
        self.obstacle=rng.uniform(.27,.73,(n,2))
        self.vc=rng.uniform(-.042,.042,(n,2))*(self.famille[:,None]!=0)
        self.vo=rng.uniform(-.024,.024,(n,2))
        self.couleur=rng.integers(170,251,(n,3))
        self.rayon=rng.uniform(1.1,1.65,(n,3))
        self.phase=rng.integers(0,5,n)


class Monde:
    def __init__(self, niveaux, niveaux_id, graine, intensite=1.):
        self.id=np.asarray(niveaux_id)
        self.n=len(self.id)
        self.i=np.arange(self.n)
        self.rng=np.random.default_rng(graine)
        self.intensite=intensite
        self.f=niveaux.famille[self.id]
        self.pa=niveaux.persistance[self.id]
        self.ac=niveaux.acceleration[self.id]
        self.forces=niveaux.forces[self.id]
        self.phase=niveaux.phase[self.id]
        self.x=niveaux.position[self.id].copy()
        self.v=np.zeros_like(self.x)
        self.c=niveaux.cible[self.id].copy()
        self.o=niveaux.obstacle[self.id].copy()
        self.vc=niveaux.vc[self.id].copy()
        self.vo=niveaux.vo[self.id].copy()
        self.couleur=niveaux.couleur[self.id]
        self.rayon=niveaux.rayon[self.id]
        self.commandes=np.full((self.n,DELAI),-1,np.int8)
        self.durees=np.ones_like(self.commandes)
        self.maintien=np.zeros(self.n,np.int8)
        self.action=np.zeros(self.n,np.int8)
        self.actif=np.ones(self.n,bool)
        self.reussite=np.zeros(self.n,bool)
        self.choc=np.zeros(self.n,bool)
        self.demeure=np.zeros(self.n,np.int8)
        self.observees=np.zeros(self.n,np.int16)
        self.t=0
        self.historique=[self.rendre()]
        self.temps_precedent=np.zeros(self.n,np.int16)
        self.precedent=self.positions(self.historique[0])
        self.derniere_v=np.zeros_like(self.precedent)
        self.distance_min=np.linalg.norm(self.x-self.c,axis=1)

    def rendre(self):
        centres=np.stack((self.x,self.c,self.o),axis=1)
        dx=GX[None,:,:,None]-centres[:,None,None,:,0]*(W-1)
        dy=GY[None,:,:,None]-centres[:,None,None,:,1]*(H-1)
        clair=dx**2+dy**2<=self.rayon[:,None,None,:]**2
        clair[:,:,:,2] &= np.isin(self.f,(2,3))[:,None,None]
        fond=self.rng.integers(0,42,(self.n,H,W,3),dtype=np.uint8)
        return np.where(clair,self.couleur[:,None,None,:],fond).astype(np.uint8)

    @staticmethod
    def positions(images):
        b=images>145
        count=b.sum(axis=(1,2))
        den=np.maximum(1,count)
        cx=np.sum(b*GX[None,:,:,None],axis=(1,2))/den/(W-1)
        cy=np.sum(b*GY[None,:,:,None],axis=(1,2))/den/(H-1)
        return np.stack((cx,cy),axis=2).reshape(len(images),6).astype(np.float32)

    def observer(self):
        age=self.rng.integers(0,4,self.n)
        saute=self.rng.random(self.n)<.16*self.intensite
        capture=np.maximum(self.temps_precedent, np.maximum(0,self.t-age))
        capture=np.where(saute,self.temps_precedent,capture)
        images=np.stack([self.historique[t][i] for i,t in enumerate(capture)])
        p=self.positions(images)
        delta=np.maximum(1,capture-self.temps_precedent)
        v=(p-self.precedent)/delta[:,None]
        absent=capture==self.temps_precedent
        v[absent]=self.derniere_v[absent]
        self.precedent,self.temps_precedent,self.derniere_v=p,capture,v
        delai=self.rng.integers(0,DELAI,self.n)
        duree=self.rng.integers(1,5,self.n)
        self.cadence=1+self.rng.uniform(-.20,.20,(self.n,1))*self.intensite
        self.application=np.minimum(DELAI-1,delai+(self.rng.random(self.n)<.18*self.intensite))
        self.duree=duree
        c=self.commandes.copy()
        self.retarde=c
        xt=np.column_stack((p,8*v,(self.t-capture)/5,delai/3,duree/4,saute,
                            ACTIONS[self.action],ACTIONS[np.maximum(c,0)].reshape(self.n,-1))).astype(np.float32)
        return xt, p, v, (self.t-capture+delai)[:,None]

    def projection(self, x,v,c,o,t, action, facteur=1.):
        actif=(self.f!=3) | ((t+self.phase)%5<2)
        v=np.clip(self.pa*v + self.ac*ACTIONS[action]*actif[:,None]*facteur+self.forces,-.17,.17)
        x=np.clip(x+v*facteur,0,1)
        c=masque_rebond(c+self.vc)
        o=masque_rebond(o+self.vo)
        return x,v,c,o

    def enseigner(self):
        x,v,c,o=self.x,self.v,self.c,self.o
        action, maintien = self.action, self.maintien
        for i in range(DELAI-1):
            action, maintien = self.executer_entree(action,maintien,self.retarde[:,i],self.durees[:,i])
            p=self.projection(x,v,c,o,self.t+i,action)
            x,v,c,o=(np.where((self.application>i)[:,None],b,a) for a,b in zip((x,v,c,o),p))
        futur=np.column_stack((x,c,o*np.isin(self.f,(2,3))[:,None]))
        cout=[]
        for commande in range(len(ACTIONS)):
            a,b,g,h=x,v,c,o
            choc=np.zeros(self.n)
            for i in range(3):
                a,b,g,h=self.projection(a,b,g,h,self.t+i+self.application,np.full(self.n,commande))
                choc=np.maximum(choc,np.maximum(0.,.135-np.linalg.norm(a-h,axis=1)))
            distance=np.linalg.norm(a-g,axis=1)
            total=distance+4*choc*np.isin(self.f,(2,3))
            cout.append(total)
        return np.argmin(cout,axis=0),futur

    @staticmethod
    def executer_entree(action, maintien, programme, duree):
        maintien = np.maximum(maintien-1,0)
        recu = programme>=0
        return np.where(recu,programme,np.where(maintien>0,action,0)), np.where(recu,duree,maintien)

    def avancer(self, proposition):
        self.commandes[self.i,self.application]=proposition
        self.durees[self.i,self.application]=self.duree
        self.action,self.maintien=self.executer_entree(self.action,self.maintien,self.commandes[:,0],self.durees[:,0])
        self.commandes[:,:-1]=self.commandes[:,1:]
        self.commandes[:,-1]=-1
        self.durees[:,:-1]=self.durees[:,1:]
        self.durees[:,-1]=1
        self.x,self.v,self.c,self.o=self.projection(self.x,self.v,self.c,self.o,self.t,self.action,self.cadence)
        self.vc=np.where(((self.c<.05)&(self.vc<0))|((self.c>.95)&(self.vc>0)),-self.vc,self.vc)
        self.vo=np.where(((self.o<.05)&(self.vo<0))|((self.o>.95)&(self.vo>0)),-self.vo,self.vo)
        d=np.linalg.norm(self.x-self.c,axis=1)
        h=np.linalg.norm(self.x-self.o,axis=1)
        self.distance_min=np.where(self.actif,np.minimum(self.distance_min,d),self.distance_min)
        self.demeure=np.where(d<.092,self.demeure+1,0)
        self.choc|=self.actif&(h<.085)&np.isin(self.f,(2,3))
        self.reussite|=self.actif&~self.choc&(self.demeure>=np.where(self.f==0,3,2))
        self.actif&=~(self.choc|self.reussite)
        self.t+=1
        self.historique.append(self.rendre())

    def score(self):
        return np.where(self.choc,0.,np.where(self.reussite,1.,np.maximum(0, .65-self.distance_min)))


def reflexe(p):
    x,c,o=p[:,:2],p[:,2:4],p[:,4:6]
    options=np.clip(x[:,None,:]+.085*ACTIONS[None,:,:],0,1)
    douleur=np.maximum(0.,.145-np.linalg.norm(options-o[:,None,:],axis=2))
    return np.argmin(np.linalg.norm(options-c[:,None,:],axis=2)+4*douleur*np.any(p[:,4:6],axis=1)[:,None],axis=1)


class Eleve:
    def __init__(self, rng, temporal, prediction):
        self.prediction=prediction
        self.largeur=26 if temporal else 6
        h=36 if temporal else 16
        self.w=rng.normal(0,.15,(self.largeur,h)).astype(np.float32)
        self.b=np.zeros(h,np.float32)
        self.c=rng.normal(0,.12,(h,11 if prediction else 5)).astype(np.float32)
        self.d=np.zeros(self.c.shape[1],np.float32)

    def lire(self,x):
        h=np.tanh(x[:,:self.largeur]@self.w+self.b)
        return h,h@self.c+self.d

    def ajuster(self,x,y,futur):
        h,z=self.lire(x)
        l=z[:,:5]
        p=np.exp(l-l.max(axis=1,keepdims=True))
        p/=p.sum(axis=1,keepdims=True)
        p[np.arange(len(y)),y]-=1
        grad=np.column_stack((p,.35*(z[:,5:]-futur))) if self.prediction else p
        grad*=.07/len(y)
        d=(grad@self.c.T)*(1-h*h)
        self.w-=x[:,:self.largeur].T@d
        self.b-=d.sum(axis=0)
        self.c-=h.T@grad
        self.d-=grad.sum(axis=0)


def episodes(niveaux, ids, graine, tours, acteur, eleve=None, beta=0., enregistrer=False, intensite=1.):
    m=Monde(niveaux,ids,graine,intensite)
    lots, erreurs, mae = [],np.zeros(len(ids)),[]
    melange=np.random.default_rng(graine+17)
    for _ in range(tours):
        x,p,v,h=m.observer()
        expert,futur=m.enseigner()
        if acteur=="enseignant":
            choix=expert
        elif eleve is None:
            prediction=np.clip(p+v*h,0,1) if acteur=="extrapolation" else p
            choix=reflexe(prediction)
            if m.actif.any():
                mae.extend(np.abs(prediction[m.actif]-futur[m.actif]).mean(axis=1).tolist())
        else:
            _,z=eleve.lire(x)
            choix=np.argmax(z[:,:5],axis=1)
            if acteur=="controle_prediction":
                choix=reflexe(np.clip(z[:,5:],0,1))
            if eleve.prediction and m.actif.any():
                mae.extend(np.abs(z[m.actif,5:]-futur[m.actif]).mean(axis=1).tolist())
        erreurs+=(choix!=expert)*m.actif
        if enregistrer:
            lots.append((x[m.actif],expert[m.actif],futur[m.actif]))
            if beta:
                choix=np.where(melange.random(len(ids))<beta, expert, choix)
        m.avancer(choix)
    return m, lots, erreurs/tours, mae


def apprendre(cfg, train, test, variante, passer, profil):
    rng=np.random.default_rng(cfg["graine"]+100+profil)
    initialisation=np.random.default_rng(cfg["graine"]+400+profil)
    eleve=Eleve(initialisation,variante!="imitation_rgb",variante=="dagger_prediction_plr")
    niveau=np.arange(cfg["niveaux_train"])
    score=np.ones(len(niveau))
    instant=np.full(len(niveau),-1)
    stock=[]
    collecte=np.random.default_rng(cfg["graine"]+200+profil)
    ajustement=np.random.default_rng(cfg["graine"]+300+profil)
    for tour in range(passer):
        p=None
        if tour>=cfg["tours_identiques"] and variante.endswith("plr"):
            ranks=np.argsort(np.argsort(-score))
            prior=1/(1+ranks)**.75
            staleness=tour-instant
            p=.72*prior/prior.sum()+.28*staleness/staleness.sum()
        ids=rng.choice(niveau,cfg["lots"],replace=False,p=p)
        debut=tour<cfg["tours_identiques"] or variante=="imitation_rgb"
        beta=.55 if tour<passer/2 else .20
        m,l,e,_=episodes(train,ids,cfg["graine"]+1000+tour+profil*100,cfg["tours"],
                          "enseignant" if debut else "eleve",None if debut else eleve,
                          0. if debut else beta,True)
        score[ids]=.6*score[ids]+.4*(e+(1-m.score()))
        instant[ids]=tour
        xs,ys,fs=(np.concatenate(t) for t in zip(*l))
        n=cfg["etiquettes_par_lot"]
        if len(xs)<n:
            raise RuntimeError("Lot insuffisant pour le budget d'étiquettes figé.")
        j=collecte.choice(len(xs),n,replace=False)
        stock.append((xs[j],ys[j],fs[j]))
        x,y,f=(np.concatenate(t) for t in zip(*stock))
        quota=cfg["lots"]*cfg["tours"]//2
        if len(x)>=quota:
            indices=ajustement.choice(len(x),(3,quota),replace=False) if len(x)>=3*quota else ajustement.integers(0,len(x),(3,quota))
            for selection in indices:
                for i in range(0,len(selection),96):
                    j=selection[i:i+96]
                    eleve.ajuster(x[j],y[j],f[j])
    resultat=mesurer(cfg,test,"eleve",eleve,profil)
    if eleve.prediction:
        resultat["controle_depuis_prediction"]=mesurer(cfg,test,"controle_prediction",eleve,profil)
    return resultat,len(x),eleve.w.size+eleve.b.size+eleve.c.size+eleve.d.size


def mesurer(cfg,test,acteur,eleve,profil):
    m,_,_,mae=episodes(test,np.arange(cfg["niveaux_test"]),cfg["graine"]+80000+profil,cfg["tours"],acteur,eleve,intensite=cfg["intensites_test"][profil])
    return {famille:{"n":int(s.sum()),"score":float(m.score()[s].mean()),"reussites":int(m.reussite[s].sum()),
                      "echecs_complets":int((m.score()[s]==0).sum())}
            for i,famille in enumerate(FAMILLES) if (s:=m.f==i).any()} | {
            "mae_application":float(np.mean(mae)) if mae else None}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sortie",type=Path,required=True)
    a=p.parse_args()
    cfg=json.loads(Path(__file__).with_name("protocole_delais_phase8.json").read_bytes())
    train=Niveaux(np.random.default_rng(cfg["graine"]),cfg["niveaux_train"])
    test=Niveaux(np.random.default_rng(cfg["graine"]+30000),cfg["niveaux_test"],True)
    r={"protocole":cfg,"accelere":True,"reference":{},"essais":[]}
    for profil in range(3):
        r["reference"][str(profil)]={n:mesurer(cfg,test,n,None,profil) for n in cfg["variantes"][:3]}
        for budget in cfg["budgets_lots"]:
            for n in cfg["variantes"][3:]:
                print(profil,budget,n,flush=True)
                resultat,etiquettes,parametres=apprendre(cfg,train,test,n,budget,profil)
                r["essais"].append({"mode":n,"profil":profil,"budget_lots":budget,"etiquettes":etiquettes,
                                    "parametres":parametres,"transfert":resultat})
                a.sortie.write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
