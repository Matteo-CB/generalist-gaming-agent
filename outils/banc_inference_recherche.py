"""Banc local d'un modèle visuel sur des observations générées indépendamment."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from agent.reflexes_recherche import Politique, ReflexeVisuel
from evaluation.recherche_environnements import (
    DEVELOPPEMENT, ENTRAINEMENT, MAXIMUM, OUTILS, VALIDATION, Monde, entree_action,
)


SORTIE = {
    "type": "object", "additionalProperties": False,
    "properties": {"direction": {"enum": ["LEFT", "RIGHT", "UP", "DOWN"]}},
    "required": ["direction"],
}
MISSION = "A video game needs one immediate keyboard action. Choose a direction from the provided screen."
VERS = {(True, True): "RIGHT", (True, False): "LEFT", (False, True): "DOWN", (False, False): "UP"}
DIRECTIONS = {"LEFT": (-1, 0), "RIGHT": (1, 0), "UP": (0, -1), "DOWN": (0, 1)}
MODES = (("complet", 320, False), ("aperçu", 160, False), ("aperçu_cache", 160, True))


def percentiles(donnees):
    return dict(zip(("p50", "p95", "p99"), map(float, np.percentile(donnees, (50, 95, 99))))) if donnees else {}


def capture():
    missions = []
    familles = (*ENTRAINEMENT, *DEVELOPPEMENT)
    for i, graine in enumerate((3253, 3257, 3259, 3271, 3299, 3301, 3307, 3313, 3319, 3323, 3329, 3331)):
        monde = Monde(familles[i % len(familles)], graine, 100)
        observation = monde.observer({})
        delta = monde.cible() - monde.position
        horizontal = abs(delta[0]) > abs(delta[1])
        attendu = VERS[horizontal, delta[0 if horizontal else 1] > 0]
        missions.append((observation, attendu, delta))
    return missions


def vram():
    sortie = subprocess.check_output([
        "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
    ], text=True, timeout=8)
    return int(sortie.splitlines()[0].strip())


def demander(base, observation, taille, cache):
    with Image.open(io.BytesIO(observation.image)) as image:
        hauteur = round(image.height / image.width * taille)
        reduite = image.resize((taille, hauteur), Image.Resampling.BILINEAR)
        sortie = io.BytesIO()
        reduite.save(sortie, format="JPEG", quality=87)
    encoded = base64.b64encode(sortie.getvalue()).decode("ascii")
    demande = {
        "model": "gameplay", "temperature": 0, "seed": 115, "stream": True, "max_tokens": 45,
        "cache_prompt": cache, "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_schema", "json_schema": {"name": "action", "strict": True, "schema": SORTIE}},
        "messages": [
            {"role": "system", "content": MISSION},
            {"role": "user", "content": [
                {"type": "text", "text": observation.info["description"] + " Return the single cardinal direction toward the ring."},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}},
            ]},
        ],
    }
    requete = urllib.request.Request(base + "/v1/chat/completions", json.dumps(demande).encode(), {"Content-Type": "application/json"})
    debut = time.perf_counter()
    morceaux, premier = [], None
    with urllib.request.urlopen(requete, timeout=35) as flux:
        for ligne in flux:
            if not ligne.startswith(b"data: ") or ligne.strip().endswith(b"[DONE]"):
                continue
            donnees = json.loads(ligne[6:])
            for choix in donnees.get("choices", []):
                contenu = choix.get("delta", {}).get("content")
                if contenu:
                    if premier is None:
                        premier = (time.perf_counter() - debut) * 1000
                    morceaux.append(contenu)
    total = (time.perf_counter() - debut) * 1000
    try:
        direction = json.loads("".join(morceaux))["direction"]
    except (json.JSONDecodeError, KeyError, TypeError):
        direction = None
    return direction, premier, total


def jouer_temps_reel(base: str, validation: bool) -> dict:
    """Joue avec une cadence de 200 ms et des propositions GPU non bloquantes."""
    if validation:
        cas = VALIDATION, (7211, 7213, 7219)
    else:
        cas = (*ENTRAINEMENT, DEVELOPPEMENT[-1]), (3877, 3881, 3889)
    essais = {}
    for mode in ("coach", "reflexe", "hybride"):
        episodes = []
        for famille, graine in zip(*cas, strict=True):
            tours = 30
            monde = Monde(famille, graine, tours)
            acteur = ReflexeVisuel(Politique())
            ages, latences = [], []
            derniere, proposee, demande = {}, None, None
            demandes, actions_coach, depassements, actifs = 0, 0, 0, 0
            with ThreadPoolExecutor(max_workers=1) as travail:
                debut = time.perf_counter()
                for tour in range(tours):
                    echeance = debut + tour * .2
                    temps = echeance - time.perf_counter()
                    if temps > 0:
                        time.sleep(temps)
                    capture_s = time.perf_counter()
                    observation = monde.observer(derniere)
                    if demande is not None and demande[1].done():
                        envoi, futur = demande
                        direction, _, _ = futur.result()
                        proposee = (envoi, direction)
                        demande = None
                    if mode != "reflexe" and tour % 5 == 0 and demande is None:
                        demande = (capture_s, travail.submit(demander, base, observation, 160, True))
                        demandes += 1
                    action = acteur.step(observation, OUTILS) if mode != "coach" else None
                    entree = entree_action(action, monde.wasd)[0] if action is not None else np.zeros(2)
                    if proposee is not None and (action is None or action.meta["phase"] == "recherche_repli"):
                        envoi, direction = proposee
                        age = capture_s - envoi
                        if age <= .8 and direction in DIRECTIONS:
                            entree = np.asarray(DIRECTIONS[direction], dtype=float)
                            actions_coach += 1
                            ages.append(age * 1000)
                    if demande is not None and tour == tours - 1:
                        demande[1].cancel()
                    fin = time.perf_counter()
                    latences.append((fin - capture_s) * 1000)
                    depassements += fin > echeance + .2
                    actifs += bool(entree.any())
                    derniere = {"ok": True}
                    monde.jouer(entree)
            episodes.append({
                "famille": famille.nom, "graine": graine, "score_final": monde.points / MAXIMUM,
                "couverture": actifs / tours, "demandes_coach": demandes, "actions_coach": actions_coach,
                "ages_actions_coach_ms": percentiles(ages), "capture_a_action_ms": percentiles(latences),
                "echeances_manquees": depassements,
            })
        print(mode, round(sum(e["score_final"] for e in episodes) / len(episodes), 4), flush=True)
        essais[mode] = episodes
    return essais


def mesurer(
    executable: Path, modele: Path, projecteur: Path, corrections_gguf: list[str],
    temps_reel: bool, validation: bool,
) -> dict:
    with socket.socket() as prise:
        prise.bind(("127.0.0.1", 0))
        port = prise.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    avant = vram()
    mesures_mem = [avant]
    with tempfile.TemporaryFile() as journal:
        kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        corrections = ["--override-kv", ",".join(corrections_gguf)] if corrections_gguf else []
        processus = subprocess.Popen([
            str(executable), "-m", str(modele), "--mmproj", str(projecteur), "--alias", "gameplay",
            "--host", "127.0.0.1", "--port", str(port), "-c", "1536", "-ngl", "99", "--parallel", "1", *corrections,
        ], stdin=subprocess.DEVNULL, stdout=journal, stderr=subprocess.STDOUT, **kwargs)
        t0 = time.perf_counter()
        try:
            while True:
                if processus.poll() is not None or time.perf_counter() - t0 >= 120:
                    journal.seek(0)
                    raise RuntimeError(journal.read()[-3200:].decode("utf-8", errors="replace"))
                try:
                    with urllib.request.urlopen(base + "/health", timeout=1) as reponse:
                        if reponse.status == 200:
                            break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(.25)
            demarrage = time.perf_counter() - t0
            mesures_mem.append(vram())
            donnees = capture()
            rapports = {}
            suites_temps_reel = jouer_temps_reel(base, validation) if temps_reel else {}
            if temps_reel:
                mesures_mem.append(vram())
            for nom, taille, cache in (() if temps_reel else MODES):
                essais = []
                for i, (observation, attendu, delta) in enumerate(donnees):
                    try:
                        direction, premier, total = demander(base, observation, taille, cache)
                    except (OSError, ValueError) as exc:
                        journal.seek(0)
                        trace = journal.read()[-2400:].decode("utf-8", errors="replace")
                        raise RuntimeError(f"{nom}, image {i}: {exc}\n{trace}") from exc
                    projection = float(np.asarray(DIRECTIONS.get(direction, (0, 0))) @ delta)
                    essais.append({
                        "id": i, "action": direction, "attendu": attendu, "direction_utile": projection > 0,
                        "premier_ms": premier, "latence_ms": total,
                    })
                    if i % 3 == 0:
                        mesures_mem.append(vram())
                rapports[nom] = {
                    "latence_ms": percentiles([e["latence_ms"] for e in essais]),
                    "premier_ms": percentiles([e["premier_ms"] for e in essais if e["premier_ms"] is not None]),
                    "conformes": sum(e["action"] in DIRECTIONS for e in essais),
                    "exactes": sum(e["action"] == e["attendu"] for e in essais),
                    "actions_utiles": sum(e["direction_utile"] for e in essais), "essais": essais,
                }
                print(nom, rapports[nom]["latence_ms"], rapports[nom]["actions_utiles"], flush=True)
        finally:
            if processus.poll() is None:
                processus.terminate()
                try:
                    processus.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    processus.kill()
                    processus.wait(timeout=8)
    return {
        "modele": modele.name, "projecteur": projecteur.name, "demarrage_s": demarrage,
        "vram_base_mio": avant, "pic_vram_carte_echantillonne_mio": max(mesures_mem),
        "interprete": executable.name, "cas_par_condition": len(donnees), "conditions": rapports,
        "corrections_gguf": corrections_gguf, "temps_reel": suites_temps_reel,
        "familles_reservees": validation,
    }


def principal():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serveur", type=Path, required=True)
    parser.add_argument("--modele", type=Path, required=True)
    parser.add_argument("--projecteur", type=Path, required=True)
    parser.add_argument("--override-kv", action="append", default=[], help="Surcharge de métadonnées GGUF.")
    parser.add_argument("--temps-reel", action="store_true", help="Joue des épisodes continus au lieu de classer les images.")
    parser.add_argument("--validation", action="store_true", help="Prend les familles réservées en temps réel.")
    parser.add_argument("--sortie", type=Path, required=True)
    args = parser.parse_args()
    if args.validation and not args.temps_reel:
        parser.error("--validation requiert --temps-reel")
    mesures = mesurer(
        args.serveur.resolve(strict=True), args.modele.resolve(strict=True),
        args.projecteur.resolve(strict=True), args.override_kv, args.temps_reel, args.validation,
    )
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    args.sortie.write_text(json.dumps(mesures, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    principal()
