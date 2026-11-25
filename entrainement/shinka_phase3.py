"""Synthèse isolée de programmes spatiaux à transitions persistantes."""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
from hashlib import sha256
from pathlib import Path

from agent.competences_spatiales import FEUILLES, GARDES, AgentSpatial, compiler
from entrainement.shinka_phase2 import RACINE, ecrire
from evaluation.phase3_xland import DEV, PROGRAMME, VALIDATION, evaluer


AMORCE = PROGRAMME
SOURCES = ("agent/competences_spatiales.py", "agent/competences_visuelles.py", "agent/arbitrage_experts.py",
           "evaluation/phase3_xland.py", "entrainement/shinka_phase3.py", "evaluation/competences_xland.py")


def empreintes():
    return {f: sha256((RACINE / f).read_text(encoding="utf-8").encode()).hexdigest() for f in SOURCES}


def lire(p):
    if p.suffix.lower() != ".json" or p.stat().st_size > 4096:
        raise ValueError("La politique doit tenir dans 4 Kio et contenir un arbre JSON.")
    s = p.read_text(encoding="utf-8-sig").strip()
    if s.startswith("EVOLVE-BLOCK-START\n") and s.endswith("\nEVOLVE-BLOCK-END"):
        s = s.split("\n", 1)[1].rsplit("\n", 1)[0]
    a = json.loads(s)
    compiler(a)
    return a


def mesurer(politique, cas=DEV):
    return evaluer(lambda _: AgentSpatial(politique, experts=True), cas)


def travailleur(fichier, dest):
    dest.mkdir(parents=True, exist_ok=True)
    initial = empreintes()
    erreur, bilan = "", {}
    try:
        bilan = mesurer(lire(fichier))
        if empreintes() != initial:
            raise RuntimeError("L'évaluateur a changé.")
    except (ValueError, OSError, RuntimeError) as exc:
        erreur = str(exc)
    ecrire(dest / "metrics.json", {
        "combined_score": bilan.get("moyenne", 0), "public": bilan, "private": {},
        "extra_data": {"cap_decisions": sum(c.budget for c in DEV)},
        "text_feedback": erreur or "Récompense native et diagnostics d'échec par cas.",
    })
    ecrire(dest / "correct.json", {"correct": not erreur, "error": erreur})
    return not erreur


def lancer(fichier, dest):
    code = "import sys; sys.path.insert(0, sys.argv.pop(1)); from entrainement.shinka_phase3 import principal; principal()"
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR", "PATH", "COMSPEC") if k in os.environ}
    env.update({"JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    with tempfile.TemporaryDirectory(prefix="spatial-v3-") as temporaire:
        env.update({"TEMP": temporaire, "TMP": temporaire})
        resultat = subprocess.run([
            sys.executable, "-I", "-c", code, str(RACINE), "travailleur",
            "--program_path", str(fichier.resolve()), "--results_dir", str(dest.resolve()),
        ], cwd=temporaire, env=env, check=False, timeout=65)
    return resultat.returncode


def aleatoire(rng, niveau=0):
    feuille = rng.choice(sorted(FEUILLES))
    if niveau == 3 or rng.random() < .37:
        return feuille
    ops = ("priorite", "si", "phase", "engager", "seuil_visites") if niveau == 0 else ("priorite", "si", "phase")
    op = rng.choice(ops)
    a, b = aleatoire(rng, niveau + 1), aleatoire(rng, niveau + 1)
    if op == "priorite":
        return [op, a, b] + ([feuille] if niveau < 2 and rng.random() < .4 else [])
    cle = rng.choice(sorted(GARDES)) if op in ("si", "phase") else rng.randint(1, 8)
    return [op, cle, a, b]


def comparer(campagnes):
    initial = empreintes()
    dossiers = {nom: Path(p).resolve(strict=True) for nom, p in campagnes}
    recherches = {}
    for nom, d in dossiers.items():
        traces = []
        for dossier in sorted(d.glob("gen_*")):
            try:
                a = lire(dossier / "main.json")
            except (OSError, ValueError):
                traces.append({"generation": dossier.name, "valide": False})
            else:
                traces.append({"generation": dossier.name, "valide": True, "politique": a, "selection": mesurer(a)})
        recherches[nom] = traces
    budgets = {len(e) for e in recherches.values()}
    if len(budgets) != 1 or min(budgets) < 2:
        raise ValueError("Les comparateurs doivent avoir le même nombre de propositions.")
    budget = budgets.pop()
    rng = random.Random(931)
    arbres, deja = [AMORCE], {compiler(AMORCE)}
    while len(arbres) < budget:
        a = aleatoire(rng)
        c = compiler(a)
        if c not in deja:
            deja.add(c)
            arbres.append(a)
    recherches["aleatoire"] = [{"generation": i, "valide": True, "politique": a, "selection": mesurer(a)} for i, a in enumerate(arbres)]
    finalistes = {
        n: max((t for t in essais if t["valide"]), key=lambda t: t["selection"]["moyenne"])["politique"]
        for n, essais in recherches.items()
    }
    finalistes["amorce_commune"] = AMORCE
    resultats = {nom: mesurer(a, VALIDATION) for nom, a in finalistes.items()}
    if empreintes() != initial:
        raise RuntimeError("L'évaluateur a changé.")
    return {
        "budget_propositions": budget, "budget_selection_decisions": budget * sum(c.budget for c in DEV),
        "empreintes": initial, "recherches": recherches, "finalistes": finalistes, "validation": resultats,
    }


def principal():
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="mode", required=True)
    for mode in ("evaluate", "travailleur"):
        e = s.add_parser(mode)
        e.add_argument("--program_path", type=Path, required=True)
        e.add_argument("--results_dir", type=Path, required=True)
    e = s.add_parser("comparer")
    e.add_argument("--campagne", action="append", nargs=2, required=True)
    e.add_argument("--sortie", type=Path, required=True)
    a = p.parse_args()
    if a.mode == "evaluate":
        raise SystemExit(lancer(a.program_path, a.results_dir))
    if a.mode == "travailleur":
        raise SystemExit(not travailleur(a.program_path, a.results_dir))
    r = comparer(a.campagne)
    a.sortie.parent.mkdir(parents=True, exist_ok=True)
    ecrire(a.sortie, r)
    for nom, v in r["validation"].items():
        print(nom, v["reussites"], round(v["moyenne"], 5))


if __name__ == "__main__":
    principal()
