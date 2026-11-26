"""Evaluate model-proposed reactive and grid programs on recorded RGB only."""
from __future__ import annotations

import ast
import base64
import io
import json
from collections import deque
from pathlib import Path
from time import perf_counter
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
from PIL import Image

from gga.protocol import tools as outils_gga14, validate as valider_gga14

from agent.phase13b import capacites13b
from agent.phase13c import compiler13c


DIRECTIONS14=((0,-1),(0,1),(-1,0),(1,0))


def chemin_grille14(bloque, depart, but):
    h,w=bloque.shape
    if not all(0<=x<w and 0<=y<h and not bloque[y,x] for x,y in (depart,but)):
        return None
    front=deque([depart])
    parents={depart:None}
    while front:
        noeud=front.popleft()
        if noeud==but:
            chemin=[]
            while parents[noeud] is not None:
                noeud,op=parents[noeud]
                chemin.append(op)
            return chemin[::-1]
        for op,(dx,dy) in enumerate(DIRECTIONS14):
            x,y=noeud[0]+dx,noeud[1]+dy
            if 0<=x<w and 0<=y<h and not bloque[y,x] and (x,y) not in parents:
                parents[x,y]=(noeud,op)
                front.append((x,y))
    return None


def lire_programme14(texte, primitive):
    """Compile a bounded Python subset to a primitive and literal operands."""
    if len(texte)>4000:
        raise ValueError("Proposition trop longue")
    texte=texte.strip()
    if texte.startswith("```") and texte.endswith("```"):
        texte=texte.split("\n",1)[1].rsplit("```",1)[0]
    arbre=ast.parse(texte)
    if len(arbre.body)!=1 or not isinstance(arbre.body[0],ast.FunctionDef):
        raise ValueError("Une seule fonction step attendue")
    f=arbre.body[0]
    sig=f.args
    if (f.name!="step" or [x.arg for x in sig.args]!=["frame_rgb","state"] or f.decorator_list
            or f.returns or any(x.annotation for x in sig.args) or sig.defaults or sig.kw_defaults
            or sig.posonlyargs or sig.kwonlyargs or sig.vararg or sig.kwarg
            or len(f.body)!=1 or not isinstance(f.body[0],ast.Return)):
        raise ValueError("Signature ou corps non admis")
    c=f.body[0].value
    if (not isinstance(c,ast.Call) or not isinstance(c.func,ast.Name) or c.func.id!=primitive
            or c.keywords or [getattr(x,"id",None) for x in c.args[:2]]!=["frame_rgb","state"]):
        raise ValueError("Primitive ou opérandes non admis")
    if len(list(ast.walk(c)))>140:
        raise ValueError("Programme hors budget")
    return valider_operandes14(primitive,tuple(ast.literal_eval(x) for x in c.args[2:]))


PARAMETRES14B={
    "reflex":("avatar_rgb","hazard_rgb","keys","tolerance"),
    "grid_bfs":("zone","dimensions","avatar_rgb","goal_rgb","wall_rgb","keys"),
}


def lire_programme_json14(texte, primitive):
    if len(texte)>4000:
        raise ValueError("Programme JSON trop long")
    objet=json.loads(texte)
    champs=PARAMETRES14B[primitive]
    if not isinstance(objet,dict) or set(objet)!={"primitive",*champs} or objet["primitive"]!=primitive:
        raise ValueError("Primitive ou champs JSON non admis")
    return valider_operandes14(primitive,tuple(objet[c] for c in champs))


def schema_architecte14(primitive):
    def tableau(n,items):
        return {"type":"array","minItems":n,"maxItems":n,"items":items}
    def entier(minimum,maximum):
        return {"type":"integer","minimum":minimum,"maximum":maximum}
    couleur=tableau(3,entier(0,255))
    disponibles={
        "avatar_rgb":couleur,"hazard_rgb":couleur,"goal_rgb":couleur,"wall_rgb":couleur,
        "keys":tableau(4,{"type":"string","minLength":1,"maxLength":20}),
        "tolerance":entier(5,95),"zone":tableau(4,entier(0,999)),"dimensions":tableau(2,entier(2,40)),
    }
    champs={"primitive":{"type":"string","enum":[primitive]},
            **{k:disponibles[k] for k in PARAMETRES14B[primitive]}}
    return {"type":"object","properties":champs,"required":list(champs),"additionalProperties":False}


def valider_operandes14(primitive,parametres):
    def couleurs(x):
        return isinstance(x,(list,tuple)) and len(x)==3 and all(type(v) is int and 0<=v<=255 for v in x)
    def touches(x):
        return isinstance(x,(list,tuple)) and len(x)==4 and all(type(v) is str and 0<len(v)<=20 for v in x)
    if primitive=="reflex":
        if len(parametres)!=4 or not all(couleurs(x) for x in parametres[:2]) or not touches(parametres[2]):
            raise ValueError("Couleurs ou commandes invalides")
        if type(parametres[3]) is not int or not 5<=parametres[3]<=95:
            raise ValueError("Tolérance invalide")
    elif primitive=="grid_bfs":
        if len(parametres)!=6:
            raise ValueError("Paramètres de grille incomplets")
        zone,dim,depart,but,murs,directions=parametres
        if (not isinstance(zone,(list,tuple)) or len(zone)!=4 or
                not all(type(n) is int and 0<=n<=999 for n in zone) or zone[0]>=zone[2] or zone[1]>=zone[3]):
            raise ValueError("Zone invalide")
        if not isinstance(dim,(list,tuple)) or len(dim)!=2 or not all(type(n) is int and 2<=n<=40 for n in dim):
            raise ValueError("Dimensions invalides")
        if not couleurs(depart) or not couleurs(but) or not couleurs(murs) or not touches(directions):
            raise ValueError("Couleurs de tuiles ou commandes invalides")
    else:
        raise ValueError("Primitive inconnue")
    return parametres


def ecart14(image,couleur):
    return np.abs(image-np.asarray(couleur,dtype=np.int16)).sum(axis=-1)


def executer_programme14(primitive,params,image):
    if primitive=="reflex":
        avatar,danger,touches,tolerance=params
        pixels=np.asarray(image.resize((112,72),Image.Resampling.BILINEAR),dtype=np.int16)
        y,x=np.where(ecart14(pixels,avatar)<tolerance)
        cy,cx=np.where(ecart14(pixels,danger)<tolerance)
        if not len(x) or not len(cx) or len(x)>250 or len(cx)>900:
            return ["continue"],{"ancre":False}
        dx,dy=cx-x.mean(),cy-y.mean()
        voisin=int(np.argmin(dx*dx+dy*dy))
        i=(2 if dx[voisin]>0 else 3) if abs(dx[voisin])>=abs(dy[voisin]) else (0 if dy[voisin]>0 else 1)
        return [touches[i]],{"ancre":True}
    zone,(colonnes,lignes),couleur_depart,couleur_but,couleur_mur,touches=params
    w,h=image.size
    x1,y1,x2,y2=zone
    grille=np.asarray(image.crop((x1*w//999,y1*h//999,x2*w//999,y2*h//999))
                      .resize((colonnes,lignes),Image.Resampling.NEAREST),dtype=np.int16)
    ecarts=[ecart14(grille,c) for c in (couleur_depart,couleur_but,couleur_mur)]
    if ecarts[0].min()>85 or ecarts[1].min()>85:
        return ["continue"],{"trajet_modele":False,"ancre":False}
    y0,x0=np.unravel_index(ecarts[0].argmin(),grille.shape[:2])
    y1,x1=np.unravel_index(ecarts[1].argmin(),grille.shape[:2])
    if (x0,y0)==(x1,y1):
        return ["continue"],{"trajet_modele":False,"ancre":False}
    murs=(ecarts[2]<52)&(ecarts[2]<ecarts[0])&(ecarts[2]<ecarts[1])
    chemin=chemin_grille14(murs,(x0,y0),(x1,y1))
    return [touches[i] for i in chemin[:4]] if chemin else ["continue"],{
        "trajet_modele":bool(chemin),"ancre":True,"longueur":len(chemin or ())}


INSTRUCTIONS14={
    "reflex": ("Choose avatar and danger RGB triples and tolerance from the screenshots. "
               "The trusted executor dodges the closest detected hazard. "),
    "grid_bfs": ("Identify the traversable grid, its bounds in coordinates 0-999 and its columns and rows. "
                "Choose representative RGB triplets for avatar, goal and wall. The trusted executor runs BFS. "),
}


def proposer14(captures, primitive, url, modele, *, thinking=False, max_tokens=1536):
    debut=perf_counter()
    champs=", ".join(("primitive",*PARAMETRES14B[primitive]))
    texte=INSTRUCTIONS14[primitive]+f"Return one strict JSON object for {primitive}, with exactly {champs}. "
    texte+="List keys in up, down, left, right order. Use RGB integers and only the public controls: "
    texte+=str(captures[0].get("controls") or "")
    contenu=[{"type":"text","text":texte}]
    for c in captures:
        with Image.open(c["image"]) as im:
            image=im.convert("RGB")
            image.thumbnail((640,640),Image.Resampling.BILINEAR)
        b=io.BytesIO()
        image.save(b,format="JPEG",quality=84)
        contenu.append({"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(b.getvalue()).decode("ascii")}})
    data={"model":modele,"temperature":0,"max_tokens":max_tokens,
          "messages":[{"role":"user","content":contenu}],
          "response_format":{"type":"json_schema","json_schema":{"name":"programme_replay","strict":True,
                                                                  "schema":schema_architecte14(primitive)}}}
    if thinking is not None:
        data["chat_template_kwargs"]={"enable_thinking":thinking}
    req=Request(url,data=json.dumps(data).encode(),headers={"Content-Type":"application/json"})
    with build_opener(ProxyHandler({})).open(req,timeout=35) as flux:
        r=json.load(flux)["choices"][0]
    return r["message"].get("content") or "",1000*(perf_counter()-debut),r.get("finish_reason")


def evaluer_replay14(replay,primitive,url,modele,*,thinking=False,max_tokens=1536):
    replay=Path(replay)
    captures=json.loads((replay/"index.json").read_bytes())
    for capture in captures:
        # Replay files are mounted next to the index in a subsequent notebook.
        capture["image"]=str(replay/Path(capture["image"]).name)
    assert len(captures)==10
    apprentissage=[captures[i] for i in (2,5,8)]
    reserves=[c for i,c in enumerate(captures) if i not in (2,5,8)]
    r={"primitive":primitive,"modele":modele,"apprentissage_s":[c["t_s"] for c in apprentissage],"test":[]}
    try:
        code,delai,fin=proposer14(apprentissage,primitive,url,modele,thinking=thinking,max_tokens=max_tokens)
        r.update(proposition=code,generation_ms=delai,finish=fin)
        debut=perf_counter()
        if fin=="length":
            raise ValueError("Sortie tronquée avant validation")
        params=lire_programme_json14(code,primitive)
        r["validation_source_ms"]=1000*(perf_counter()-debut)
    except Exception as exc:
        r["erreur"]=f"{type(exc).__name__}: {exc}"
        return r
    for c in reserves:
        with Image.open(c["image"]) as f:
            image=f.convert("RGB")
        w,h=image.size
        cap,ops=capacites13b(c["controls"] or "",c["description"] or "",outils_gga14(w,h))
        debut=perf_counter()
        try:
            plan,preuve=executer_programme14(primitive,params,image)
            action=compiler13c(plan,cap,ops,w,h)
            if action is None:
                raise ValueError("Commande hors capacités")
            valider_gga14(action.tool,action.params,w,h)
            r["test"].append({"t_s":c["t_s"],"ms":1000*(perf_counter()-debut),"valide_sdk":True,
                              "plan":plan,**preuve})
        except Exception as exc:
            r["test"].append({"t_s":c["t_s"],"ms":1000*(perf_counter()-debut),"valide_sdk":False,
                              "erreur":f"{type(exc).__name__}: {exc}"})
    r["validation_totale_ms"]=r["validation_source_ms"]+sum(x["ms"] for x in r["test"])
    r["portee"]="Test RGB hors ligne. Un trajet BFS ne prouve que la traversabilité dans la grille reconstruite."
    return r
