"""Phase 13C simultaneous inputs and short constrained actor replies."""
from __future__ import annotations

import json

from agent.phase13b import AgentPhase13B, ClientQwen13B, compiler13b, intention13b, schema13b
from gga.protocol import MAX_KEYS


VOIR_MAX13C = 42
OPPOSEES13C = (
    ("ArrowLeft","ArrowRight"), ("ArrowUp","ArrowDown"), ("a","d"), ("w","s"),
)
ACTEUR13C = (
    'Play toward the public goal. Read NOW and return one line of compact JSON: '
    '{"see":"avatar near left edge","plan":["KEY"]}. Describe location, target or danger '
    'in 3-6 words, at most 42 characters. Default to ONE intent ["KEY"], ["KEY+hX,Y"] '
    'or ["continue"] to keep moving or aiming smoothly. Combine movement and pointer '
    'in one string with +, e.g. ["d+h750,500"]. Use 2-4 intents only for discrete grid '
    'taps or distinct UI clicks. Never oscillate opposite directions in one plan. '
    'Use LAST to avoid failed directions and missed click locations. Act on visible menu buttons. '
    'Use wait only when releasing input helps.'
)


def schema13c(cap, ops):
    return schema13b(cap,ops,voir_max=VOIR_MAX13C)


def lire_plan13c(texte, fin):
    if fin=="length":
        return "",[]
    try:
        objet=json.loads(texte)
    except (TypeError,ValueError):
        return "",[]
    if not isinstance(objet,dict) or set(objet)!={"see","plan"}:
        return "",[]
    voir,plan=objet["see"],objet["plan"]
    if (not isinstance(voir,str) or len(voir)>VOIR_MAX13C or
            not isinstance(plan,list) or not 1<=len(plan)<=4 or
            not all(isinstance(element,str) for element in plan)):
        return "",[]
    return voir,plan


def directions_opposees13c(cles):
    return any(a in cles and b in cles for a,b in OPPOSEES13C)


def preparer_plan13c(plan, touches, ops, bloque=()):
    if len(plan)<2:
        return plan
    intentions=[intention13b(p,touches,ops) for p in plan]
    if any(i is None for i in intentions):
        return plan
    claviers=[(p,cles) for p,(cles,ptr) in zip(plan,intentions) if cles and ptr is None]
    souris=[(p,ptr) for p,(cles,ptr) in zip(plan,intentions) if ptr and not cles]
    if len(plan)==len(claviers) and directions_opposees13c({k for _,cles in claviers for k in cles}):
        candidats=[p for p,cles in claviers
                   if not directions_opposees13c(cles) and not set(cles).intersection(bloque)]
        return [candidats[0] if candidats else plan[0]]
    if len(souris)!=1 or len(plan)!=len(claviers)+1 or len(plan) not in (2,3):
        return plan
    ptr,pointeur=souris[0]
    if len(plan)==3 and (pointeur[0] not in {"h","m","c"} or any(len(cles)!=1 for _,cles in claviers)):
        return plan
    cles=[cle for _,groupe in claviers for cle in groupe]
    if len(cles)>MAX_KEYS or len(cles)!=len(set(cles)) or directions_opposees13c(cles):
        return plan
    return ["+".join([*(p for p,_ in claviers),ptr])]


def compiler13c(plan, cap, ops, w, h, held=(), bloque=()):
    retenu=preparer_plan13c(plan,cap.cles.values(),ops,bloque)
    return compiler13b(retenu,cap,ops,w,h,held,tenir_final=True)


class ClientQwen13C(ClientQwen13B):
    tokens_acteur=96
    tokens_coach=96


class AgentPhase13C(AgentPhase13B):
    prompt_acteur13b=ACTEUR13C
    construire_schema13b=staticmethod(schema13c)
    client13b=ClientQwen13C

    def _lire_plan_acteur13b(self, texte, fin):
        return lire_plan13c(texte,fin)

    def _compiler_plan_acteur13b(self, plan, w, h, held):
        touches=self.cap.cles.values()
        bloque=()
        precedent=self.effet13b.precedent
        if precedent and self.effet13b.repetitions>=2 and len(precedent[0])==1:
            essai=intention13b(precedent[0][0],touches,self.ops12)
            if essai and essai[1] is None:
                bloque=essai[0]
        retenu=preparer_plan13c(plan,touches,self.ops12,bloque)
        return retenu,compiler13b(retenu,self.cap,self.ops12,w,h,held,tenir_final=True)
