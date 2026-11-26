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
    parametres=tuple(ast.literal_eval(x) for x in c.args[2:])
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
    "reflex": ("Return only valid Python: def step(frame_rgb, state): then one return statement "
               "return reflex(frame_rgb,state,avatar_rgb,hazard_rgb,[up,down,left,right],tolerance). "
               "Use only RGB triples with integers 0-255 and tolerance 5-95. Inspect avatar and nearest danger. "),
    "grid_bfs": ("Return only valid Python: def step(frame_rgb, state): then one return statement "
                "return grid_bfs(frame_rgb,state,[xmin,ymin,xmax,ymax],[cols,rows],avatar_rgb,stairs_rgb,"
                "wall_rgb,[up,down,left,right]). Grid coordinates span 0-999; cols and rows are 2-40. "
                "Infer tile centres, recognised obstacles, the avatar and goal from RGB. "),
}


def proposer14(captures, primitive, url, modele, *, thinking, max_tokens=550):
    debut=perf_counter()
    texte=INSTRUCTIONS14[primitive]+"No markdown or imports. Use only these public controls. "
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
          "messages":[{"role":"user","content":contenu}]}
    if thinking:
        data["chat_template_kwargs"]={"enable_thinking":True}
    req=Request(url,data=json.dumps(data).encode(),headers={"Content-Type":"application/json"})
    with build_opener(ProxyHandler({})).open(req,timeout=35) as flux:
        r=json.load(flux)["choices"][0]
    return r["message"].get("content") or "",1000*(perf_counter()-debut),r.get("finish_reason")


def evaluer_replay14(replay,primitive,url,modele,*,thinking,max_tokens=550):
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
        params=lire_programme14(code,primitive)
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
