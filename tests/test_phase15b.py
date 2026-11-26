from contextlib import contextmanager
from dataclasses import replace
from threading import Barrier, Event

import numpy as np
import pytest

pytest.importorskip("gga.protocol")
from gga.protocol import tools, validate

from agent.autopilot15 import (Cluster15, Controle15, EtatPilotage15, Geometrie15, Programme15,
                               assainir15, causaliser15, chemin15, intention15, lire15)
from agent.phase13b import capacites13b, intention13b
from agent.phase15b import AgentPhase15B, Capture15B, agrandir15b, raccourcir15b, syntaxe15b
from evaluation.phase15b_gpu import parallele15b


TOUCHES=("ArrowUp","ArrowDown","ArrowLeft","ArrowRight")
VERT=(50,220,110)
FOND=(20,35,60)
HUD=(245,220,25)
MUR=(110,130,140)


def frame(x=60):
    im=np.zeros((140,224,3),np.uint8)
    im[:]=FOND
    im[56:63,x:x+7]=VERT
    im[2:8,35:58]=HUD
    im[25:100,130:137]=MUR
    return im


def table():
    return (Cluster15("C0",VERT,9,.2,1,True,(290,425)),
            Cluster15("C1",FOND,9,90.,1,False,(500,500)),
            Cluster15("C2",HUD,9,.2,1,False,(190,30)),
            Cluster15("C3",MUR,9,2.,1,False,(590,430)))


def test_boot_commence_deux_contextes_en_parallele():
    bar=Barrier(2)
    fermes=[]
    @contextmanager
    def moteur(k):
        bar.wait(timeout=2)
        try:
            yield k
        finally:
            fermes.append(k)
    with parallele15b(moteur("acteur"),moteur("architecte")) as v:
        assert v==("acteur","architecte")
    assert set(fermes)=={"acteur","architecte"}


def test_collecte_reste_dans_worker(monkeypatch):
    entre,sort=Event(),Event()
    def ajouter(self,*args):
        entre.set()
        assert sort.wait(2)
    monkeypatch.setattr(Capture15B,"ajouter",ajouter)
    a=AgentPhase15B(lambda *args,**kw: "")
    try:
        from types import SimpleNamespace
        a.cap,a.ops12=capacites13b("Use arrow keys.", "", tools(800,600))
        a._capturer15b(SimpleNamespace(image=b"frame",held={"keys":["ArrowRight"]}),1.,(800,600))
        assert entre.wait(1) and not a.futur_capture15b.done()
    finally:
        sort.set()
        a.fermer11()


def test_attribution_causale_hud_sol():
    frames=[frame(x) for x in (60,68,76,84,92,100)]
    clusters=causaliser15(table(),frames,[(i,3,i+1) for i in range(5)])
    avatar,sol,hud,mur=clusters
    assert avatar.causal_motion>=.24 and not avatar.in_hud
    assert hud.in_hud and mur.causal_motion==0.
    assert sol.walkable_hint and not mur.walkable_hint
    import json
    base={"mode":"grid_bfs","avatar_id":"C0","goal_ids":[],"wall_ids":["C3"],"hazard_ids":[],
          "move_keys":dict(zip(("up","down","left","right"),TOUCHES)),"action_key":None}
    assert lire15(json.dumps(base),clusters,TOUCHES,()).avatar_id=="C0"
    for faux in ("C2","C3"):
        with pytest.raises(ValueError):
            lire15(json.dumps({**base,"avatar_id":faux}),clusters,TOUCHES,())


def test_grille_224_sol_et_mur_observe():
    c=table()
    p=Programme15("grid_bfs","C0",(),(),("C1","C3"),TOUCHES)
    g=Geometrie15((0,0,224,140),(10.,10.),True)
    images=[frame(x) for x in (60,62,63,66,60,62,60)]
    p=assainir15(p,c,images,g)
    assert p.wall_ids==("C3",)
    etat=EtatPilotage15(causal=True)
    plan,preuve=intention15(p,c,images[0],g,etat)
    assert preuve["trajet_bfs"] and plan
    orig=etat.depart
    voisin=(orig[0]+1,orig[1])
    etat.attente=(orig,voisin)
    etat.avance_confirmee=True
    intention15(p,c,images[0],g,etat)
    assert voisin in etat.murs_observes
    vide=np.zeros((2,6),bool)
    assert len(chemin15(vide,(0,0),set(),set(),loin=True)[0])==6


def test_watchdog_apres_douze_sans_deplacement():
    p=Programme15("reflex_action","C0",(),(),(),TOUCHES)
    c=Controle15(p,table(),None,0.,0.,etat=EtatPilotage15(causal=True))
    assert c.tick(frame(),0.,.015,"PLAYING")[1] is None
    assert c.tick(frame(),11.9,.015,"PLAYING")[1] is None
    assert c.tick(frame(),12.,.015,"PLAYING")[1]=="stagne"


def test_grammaire_courte_limite_et_compilation_sdk():
    import re
    cap,ops=capacites13b("Move using WASD and arrow keys. Click or move mouse.", "",tools(1600,1000))
    motif=re.compile(syntaxe15b(cap,ops))
    assert motif.fullmatch("w+d+h75,50")
    assert not motif.fullmatch("w+d+a+h75,50")
    assert not motif.fullmatch("h750,500")
    assert raccourcir15b("d200,500>700,999")=="d20,50>70,99"
    assert agrandir15b("h00,99")=="h5,995"
    a=AgentPhase15B(lambda *args,**kw: "")
    try:
        a.cap,a.ops12=cap,ops
        a.effet13b.precedent=None
        plan,action=a._compiler_plan_acteur13b(["w+d+h75,50"],1600,1000,[])
        assert intention13b(plan[0],cap.cles.values(),ops)[1]==("h",((755,505),))
        validate(action.tool,action.params,1600,1000)
    finally:
        a.fermer11()


def test_repli_ne_reinitialise_pas_deux_fois():
    from gga.protocol import Observation
    a=AgentPhase15B(lambda *args,**kw: ("",0,0,"stop"))
    try:
        o=Observation(b"",0.,{"controls":"Use ArrowRight.","width":800,"height":600})
        a.step(o,tools(800,600))
        assert a.index_partie==1
    finally:
        a.fermer11()
