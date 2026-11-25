"""Recherche de contrôleurs déclaratifs avec un évaluateur natif indépendant."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from agent.affordances_spatiales import OPERATIONS, SELECTION, SIGNES, AgentAffordances, compiler_selection
from entrainement.shinka_phase2 import AMORCE, RACINE, ecrire
from evaluation.competences_xland import Cas
from evaluation.phase3_xland import evaluer


DEV = tuple(Cas(monde, but, graine, 180) for monde, but, graine in (
    ("MiniGrid-UnlockPickUp", "ramasser", 8501), ("MiniGrid-BlockedUnlockPickUp", "ramasser", 8521),
    ("MiniGrid-BlockedUnlockPickUp", "ramasser", 8537), ("MiniGrid-LockedRoom", "but", 8543),
    ("MiniGrid-FourRooms", "but", 8563),
))
CONFIRMATION = tuple(Cas(monde, but, graine, 240) for monde, but in (
    ("MiniGrid-BlockedUnlockPickUp", "ramasser"), ("MiniGrid-FourRooms", "but"),
    ("MiniGrid-LockedRoom", "but"), ("MiniGrid-UnlockPickUp", "ramasser"), ("MiniGrid-MemoryS16", "paire"),
) for graine in (8713, 8719))


def empreintes():
    chemins = (
        "agent/affordances_spatiales.py", "agent/competences_spatiales.py", "agent/competences_visuelles.py",
        "evaluation/competences_xland.py", "evaluation/phase3_xland.py", "entrainement/shinka_phase4.py",
    )
    return {p: hashlib.sha256((RACINE / p).read_bytes()).hexdigest() for p in chemins}


def lire(chemin):
    if chemin.suffix != ".json" or chemin.stat().st_size > 4096:
        raise ValueError("Entrée limitée à un arbre JSON de 4 Kio.")
    contenu = chemin.read_text(encoding="utf-8-sig").strip()
    if contenu.startswith("EVOLVE-BLOCK-START\n") and contenu.endswith("\nEVOLVE-BLOCK-END"):
        contenu = contenu.split("\n", 1)[1].rsplit("\n", 1)[0]
    programme = json.loads(contenu)
    compiler_selection(programme)
    return programme


def mesurer(programme, episodes):
    return evaluer(lambda _: AgentAffordances(AMORCE, selection=programme), episodes)


def travailleur(fichier, dossier):
    avant = empreintes()
    bilan, erreur = {}, ""
    try:
        bilan = mesurer(lire(fichier), DEV)
        if avant != empreintes():
            raise RuntimeError("Empreinte de l'évaluateur modifiée.")
    except (OSError, ValueError, RuntimeError) as exc:
        erreur = str(exc)
    ecrire(dossier / "metrics.json", {
        "combined_score": bilan.get("moyenne", 0.), "public": bilan, "private": {},
        "extra_data": {"budget": sum(c.budget for c in DEV)},
        "text_feedback": erreur or "Récompenses natives, hypothèses infirmées et échecs par épisode.",
    })
    ecrire(dossier / "correct.json", {"correct": not erreur, "error": erreur})
    return int(bool(erreur))


def isoler(fichier, dossier):
    script = ("import sys; sys.path.insert(0, sys.argv.pop(1)); "
              "from entrainement.shinka_phase4 import principal; principal()")
    environnement = {cle: os.environ[cle] for cle in ("SYSTEMROOT", "WINDIR", "PATH", "COMSPEC") if cle in os.environ}
    with tempfile.TemporaryDirectory(prefix="gga-programme-") as temporaire:
        environnement.update(TEMP=temporaire, TMP=temporaire, JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1")
        retour = subprocess.run(
            [sys.executable, "-I", "-c", script, str(RACINE), "travailleur", "--program_path",
             str(fichier.resolve()), "--results_dir", str(dossier.resolve())],
            env=environnement, cwd=temporaire, check=False, timeout=70,
        )
    return retour.returncode


def aleatoire(rng, niveau=0):
    feuilles = sorted(OPERATIONS)
    if niveau >= 2 or rng.random() < .27:
        return rng.choice(feuilles)
    if rng.random() < .50:
        return ["si", rng.choice(sorted(SIGNES)), aleatoire(rng, niveau + 1), aleatoire(rng, niveau + 1)]
    enfants = rng.sample(feuilles, rng.randint(2, len(feuilles)))
    if rng.random() < .5:
        enfants[0] = aleatoire(rng, niveau + 1)
    return ["cascade", *enfants]


def comparer(dossier, budget):
    avant = empreintes()
    shinka = []
    for generation in sorted(dossier.glob("gen_*")):
        try:
            programme = lire(generation / "main.json")
        except (OSError, ValueError):
            programme = None
        shinka.append(programme)
    if len(shinka) != budget:
        raise ValueError("La campagne doit avoir exactement le budget prévu de générations.")
    rng = random.Random(8123)
    hasard = [SELECTION]
    uniques = {compiler_selection(SELECTION)}
    while len(hasard) < budget:
        proposition = aleatoire(rng)
        arbre = compiler_selection(proposition)
        if arbre not in uniques:
            hasard.append(proposition)
            uniques.add(arbre)
    pistes = {nom: [{"programme": p, "selection": mesurer(p, DEV) if p is not None else None} for p in programmes]
              for nom, programmes in (("shinka", shinka), ("hasard", hasard))}
    finalistes = {"amorce": SELECTION}
    for nom, evaluations in pistes.items():
        finalistes[nom] = max((v for v in evaluations if v["selection"] is not None),
                              key=lambda v: v["selection"]["moyenne"])["programme"]
    confirmation = {nom: mesurer(p, CONFIRMATION) for nom, p in finalistes.items()}
    if empreintes() != avant:
        raise RuntimeError("Empreinte de l'évaluateur modifiée.")
    return {"budget_par_methode": budget, "plafond_decisions_par_methode": budget * sum(c.budget for c in DEV),
            "empreintes": avant, "pistes": pistes, "finalistes": finalistes, "confirmation": confirmation}


def principal():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    for nom in ("evaluate", "travailleur"):
        a = modes.add_parser(nom)
        a.add_argument("--program_path", type=Path, required=True)
        a.add_argument("--results_dir", type=Path, required=True)
    c = modes.add_parser("comparer")
    c.add_argument("--campagne", type=Path, required=True)
    c.add_argument("--budget", type=int, required=True)
    c.add_argument("--sortie", type=Path, required=True)
    a = p.parse_args()
    if a.mode == "evaluate":
        raise SystemExit(isoler(a.program_path, a.results_dir))
    if a.mode == "travailleur":
        raise SystemExit(travailleur(a.program_path, a.results_dir))
    rapport = comparer(a.campagne, a.budget)
    ecrire(a.sortie, rapport)
    print({n: round(v["moyenne"], 5) for n, v in rapport["confirmation"].items()})


if __name__ == "__main__":
    principal()
