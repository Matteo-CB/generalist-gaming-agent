"""Banc en temps réel pour les deux modèles de gameplay, avec réponse tardive écartée."""
from __future__ import annotations

import argparse
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
from time import perf_counter
import urllib.request

from PIL import Image

from agent.candidat_phase7 import AgentPhase7
from agent.commandes_phase7 import canonique_commande, capacites_publiques
from agent.protocole import Action
from evaluation.phase7_gameworld import campagne
from outils.lancer_shinka_phase2 import attendre

CAS_MODELES = (("01_2048", "01_01", (15731, 15733)), ("09_cubefield", "09_01", (15737, 15739)))
KEY_CONTROL = {"type": "function", "function": {"name": "key_control", "description": "Apply keyboard controls for one step.",
               "parameters": {"type": "object", "properties": {
                   "key_hold": {"type": "array", "items": {"type": "string"}},
                   "key_tap": {"type": "array", "items": {"type": "string"}}}}}}
ATTENTE_MODELE = {"type": "function", "function": {"name": "wait", "description": "Wait one game step.",
                 "parameters": {"type": "object", "properties": {}}}}


def image_modele(jpeg):
    with Image.open(io.BytesIO(jpeg)) as image:
        mini = image.convert("RGB")
    mini.thumbnail((448, 320))
    sortie = io.BytesIO()
    mini.save(sortie, format="JPEG", quality=86)
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," +
            base64.b64encode(sortie.getvalue()).decode("ascii")}}


def decoder_modele(message, joueur):
    calls = message.get("tool_calls") or ()
    if calls:
        fonction = calls[0]["function"]
        return fonction["name"], json.loads(fonction.get("arguments", "{}"))
    texte = message.get("content") or ""
    trouve = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", texte, re.S)
    if trouve:
        appel = json.loads(trouve[1])
        return appel["name"], appel.get("arguments", {})
    if joueur:
        appel = re.search(r"<function=(\w+)>(.*?)</function>", texte, re.S)
        if appel:
            return appel[1], {p: json.loads(v.strip()) for p,v in
                              re.findall(r"<parameter=(\w+)>(.*?)</parameter>", appel[2], re.S)}
    raise ValueError("Appel de contrôle absent")


def demander_modele(base, joueur, obs, precedent, precedent_action, touches):
    joueur1 = joueur == "Player-1-9B"
    description, controles = (str(obs.info.get(k, "")) for k in ("description", "controls"))
    if joueur1:
        systeme = ("Select one control action. Use key_control with key_hold or key_tap, or wait. "
                   f"Allowed keys: {', '.join(k.casefold() for k in touches)}.")
    else:
        systeme = (
            'Return one <tool_call>{"name":"computer_use","arguments":{"action":"press_key","key":"ArrowLeft"}}'
            '</tool_call> or an action with "action":"wait". Coordinates would be in 0–1000. '
            f"Allowed keys for press_key: {', '.join(touches)}."
        )
    contenu = []
    if precedent:
        contenu = [{"type":"text","text":"# Previous steps\nPrevious game screen:\n"}, image_modele(precedent),
                   {"type":"text","text":f"\nPrevious action:\n{precedent_action}\n"}]
    contenu += [{"type":"text","text":f"# Current step\nGoal: {description[:650]}\nControls: {controles[:650]}\nCurrent game screen:"},
                image_modele(obs.image)]
    req = {"model":"joueur", "temperature":0, "max_tokens":96, "seed":177,
           "chat_template_kwargs":{"enable_thinking":False}, "messages":[
               {"role":"system","content":systeme}, {"role":"user","content":contenu}]}
    if joueur1:
        req.update(tools=[KEY_CONTROL, ATTENTE_MODELE], tool_choice="auto")
    request = urllib.request.Request(base + "/v1/chat/completions", json.dumps(req).encode(),
                                     {"Content-Type":"application/json"})
    with urllib.request.urlopen(request, timeout=7) as flux:
        message = json.load(flux)["choices"][0]["message"]
    outil, a = decoder_modele(message, joueur1)
    if outil == "wait" or a.get("action") == "wait":
        return ("wait", None, 120)
    if joueur1 and outil == "key_control":
        maintien = a.get("key_hold", ())
        liste = maintien or a.get("key_tap", ())
        if len(liste) == 1 and (cle := canonique_commande(liste[0])) in touches:
            return ("press_key", cle, 155 if maintien else 45)
    if not joueur1 and outil == "computer_use" and a.get("action") == "press_key" and (
        cle := canonique_commande(str(a.get("key", "")))) in touches:
        return ("press_key", cle, 125)
    raise ValueError("Commande hors interface ou hors liste")


class ActeurLocalRT:
    def __init__(self, base, nom, pool, hybride):
        self.base, self.nom, self.pool = base, nom, pool
        self.hybride = AgentPhase7() if hybride else None
        self.futur = None
        self.historique = deque(maxlen=4)
        self.dernier = "wait"

    def __call__(self, obs, outils):
        rapide = self.hybride.step(obs, outils) if self.hybride else Action("wait", {"duration_ms":120})
        resultat = None
        meta = {"phase": "neural_attente"}
        if self.futur and self.futur[1].done():
            origine, futur = self.futur
            self.futur = None
            age = 1000 * (perf_counter() - origine)
            try:
                outil, cle, duree = futur.result()
                if age <= 1100:
                    params = {"key":cle, "hold_ms":duree} if cle else {"duration_ms":duree}
                    resultat = Action(outil, params, {"phase":"neural_frais","age_conseil_ms":round(age,1)})
                else:
                    meta = {"phase":"neural_perime","age_conseil_ms":round(age,1)}
            except (OSError, TypeError, ValueError, KeyError, IndexError, AttributeError):
                meta = {"phase":"neural_invalide","age_conseil_ms":round(age,1)}
        profil = capacites_publiques(str(obs.info.get("controls","")))
        if self.futur is None and profil.touches:
            avant = self.historique[0] if len(self.historique) >= 2 else None
            self.futur = (perf_counter(), self.pool.submit(demander_modele, self.base, self.nom, obs, avant,
                                                         self.dernier, profil.touches))
        self.historique.append(obs.image)
        if resultat is not None and (self.hybride is None or rapide.meta.get("phase") in {
            "attente", "navigation", "navigation_masquee", "action_indisponible"
        }):
            self.dernier = resultat.params.get("key", resultat.tool)
            return resultat
        if self.hybride:
            self.dernier = rapide.params.get("key", rapide.tool)
            if resultat is not None:
                rapide.meta["age_conseil_ms"] = resultat.meta["age_conseil_ms"]
            return rapide
        return Action("wait", {"duration_ms":120}, meta)


def evaluer_modele(serveur, mode, template, source, port_banc, budget):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    commande = [str(serveur), "-m", mode["modele"], "--mmproj", mode["projecteur"],
                "--alias", "joueur", "--host", "127.0.0.1", "--port", str(port),
                "-c", "3072", "-ngl", "99", "--parallel", "1", "--cache-ram", "0",
                "--image-max-tokens", "256"]
    if template and mode["nom"] == "Player-1-9B":
        commande.extend(("--jinja", "--chat-template-file", str(template)))
    debut = perf_counter()
    opts = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    proc = subprocess.Popen(commande, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **opts)
    try:
        attendre(base, proc)
        demarrage = perf_counter() - debut
        with ThreadPoolExecutor(max_workers=1) as pool:
            ext = {n: (lambda _, h=h: ActeurLocalRT(base, mode["nom"], pool, h))
                   for n, h in (("modele_seul", False), ("modele_acgx", True))}
            mesures = campagne(source, CAS_MODELES, budget, ("acgx3", *ext), port_banc, politiques_externes=ext)
            return {"demarrage_s": demarrage, "mesures": mesures}
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=8)


def principal():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("gameworld","serveur","config","sortie"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--template-player1",type=Path)
    p.add_argument("--modele", required=True)
    p.add_argument("--budget", type=int, default=135)
    p.add_argument("--port", type=int, default=8397)
    a = p.parse_args()
    source, sortie = a.gameworld.resolve(strict=True), a.sortie.resolve()
    cfg = next(m for m in json.loads(a.config.read_bytes()) if m["nom"] == a.modele)
    serveur = a.serveur.resolve(strict=True)
    template = a.template_player1.resolve(strict=True) if a.template_player1 else None
    os.chdir(source)
    sys.path.insert(0,str(source))
    valeur = evaluer_modele(serveur,cfg,template,source,a.port,a.budget)
    sortie.write_text(json.dumps({"modele": a.modele, **valeur},ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    principal()
