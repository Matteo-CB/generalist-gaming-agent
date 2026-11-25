"""Compare des modèles locaux au hasard dans l'interface publique de GameDojo."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from outils.lancer_shinka_phase2 import attendre


CASES = (("terraria/king_slime", 1501), ("terraria/eye_of_cthulhu", 1511))
TOURS = 18
MACROS = {
    "WAIT": (), "LEFT": ("A",), "RIGHT": ("D",), "JUMP": ("Space",), "ATTACK": ("J",),
    "LEFT_JUMP": ("A", "Space"), "RIGHT_JUMP": ("D", "Space"),
    "LEFT_ATTACK": ("A", "J"), "RIGHT_ATTACK": ("D", "J"),
}
SCHEMA = {
    "type": "object", "properties": {"action": {"enum": list(MACROS)}},
    "required": ["action"], "additionalProperties": False,
}


def demander(base, image):
    rgb = Image.fromarray(image)
    rgb.thumbnail((320, 320))
    b = io.BytesIO()
    rgb.save(b, format="JPEG", quality=87)
    image_url = "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode("ascii")
    d = {
        "model": "joueur", "temperature": 0, "seed": 112, "max_tokens": 35,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_schema", "json_schema": {"name": "commande", "strict": True, "schema": SCHEMA}},
        "messages": [
            {"role": "system", "content": "Choose one action for a 2D platform boss game from the visible frame. Stay alive and hit the boss. A/D move, Space jumps, J attacks."},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": image_url}}]},
        ],
    }
    lancement = time.perf_counter()
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(d).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=35) as flux:
        reponse = json.load(flux)
    elapsed = (time.perf_counter() - lancement) * 1000
    try:
        action = json.loads(reponse["choices"][0]["message"]["content"]).get("action")
    except (ValueError, IndexError, KeyError, TypeError, AttributeError):
        action = None
    return action if isinstance(action, str) and action in MACROS else None, elapsed


def evaluer(bossbench, choix):
    mesures = []
    for cas, graine in CASES:
        env = bossbench.make_policy_env(cas)
        latences, demandes = [], []
        somme, refuses = 0.0, 0
        try:
            obs, info = env.reset(seed=graine, options={"tier": "normal"})
            rng = random.Random(graine)
            for _ in range(TOURS):
                proposition, ms = choix(obs, rng)
                demandes.append(proposition)
                latences.append(ms)
                refuses += proposition is None
                paquet = bossbench.format_packet([MACROS.get(proposition, ())] * 6)
                obs, r, fini, tronque, info = env.step(paquet)
                somme += float(r)
                if fini or tronque:
                    break
            verdict = env.unwrapped.verifier()
            mesures.append({
                "cas": cas, "graine": graine, "decisions": len(demandes), "reponses_invalides": refuses,
                "gain_natif": somme, "victoire": bool(verdict.get("win", False)),
                "degats_normalises": float(verdict["boss_damage"]) if "boss_damage" in verdict else None,
                "latence_ms": dict(zip(("p50", "p95", "p99"), map(float, np.percentile(latences, (50, 95, 99))))),
                "actions": demandes, "temps_simule": float(info["timing"]["elapsed_seconds"]),
            })
        finally:
            env.close()
    return mesures


def mode_local(serveur, config, bossbench):
    modele = Path(config["modele"]).resolve(strict=True)
    projecteur = Path(config["projecteur"]).resolve(strict=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    opts = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    proc = subprocess.Popen([
        str(serveur), "-m", str(modele), "--mmproj", str(projecteur), "--alias", "joueur",
        "--host", "127.0.0.1", "--port", str(port), "-c", "1536", "-ngl", "99", "--parallel", "1",
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, **opts)
    try:
        attendre(base, proc)
        return evaluer(bossbench, lambda image, rng: demander(base, image))
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=8)


def principal():
    p = argparse.ArgumentParser(description=__doc__)
    for champ in ("gamedojo", "serveur", "config", "sortie"):
        p.add_argument("--" + champ, type=Path, required=True)
    args = p.parse_args()
    source = args.gamedojo.resolve(strict=True)
    sys.path.insert(0, str(source / "environments" / "games" / "prototype"))
    import bossbench

    config = json.loads(args.config.read_text(encoding="utf-8"))
    mesures = {"aleatoire": evaluer(bossbench, lambda image, rng: (rng.choice(tuple(MACROS)), 0.0))}
    for m in config:
        mesures[m["nom"]] = mode_local(args.serveur.resolve(strict=True), m, bossbench)
        print(m["nom"], [p["degats_normalises"] for p in mesures[m["nom"]]], flush=True)
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    args.sortie.write_text(json.dumps({
        "environnement": "GameDojo PolicyEnv", "mode": "paused", "decisions_max_par_episode": TOURS,
        "macros": MACROS, "resultats": mesures,
    }, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    principal()
