"""Évaluation structurelle pour ShinkaEvolve et témoin aléatoire de même budget."""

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

from agent.competences_visuelles import ACTIONS, CONDITIONS, compiler
from evaluation.competences_xland import DEVELOPPEMENT, ENTRAINEMENT, VALIDATION, evaluer


RACINE = Path(__file__).resolve().parents[1]
AMORCE = ["priorite", "but", "porte", "cle", "deposer", "obstacle", "objet", "explorer"]
PERIMETRE = (
    "agent/competences_visuelles.py", "evaluation/competences_xland.py",
    "entrainement/shinka_phase2.py",
)


def empreintes():
    return {p: sha256((RACINE / p).read_text(encoding="utf-8").encode()).hexdigest() for p in PERIMETRE}


def lire_candidat(chemin):
    if chemin.suffix.lower() != ".json" or chemin.stat().st_size > 4096:
        raise ValueError("Le candidat doit être un fichier JSON de 4 Kio au plus.")
    texte = chemin.read_text(encoding="utf-8-sig").strip()
    debut, fin = "EVOLVE-BLOCK-START\n", "\nEVOLVE-BLOCK-END"
    if texte.startswith(debut) and texte.endswith(fin):
        texte = texte[len(debut):-len(fin)]
    candidat = json.loads(texte)
    compiler(candidat)
    return candidat


def mesurer_selection(arbre):
    formation = evaluer(arbre, ENTRAINEMENT)
    developpement = evaluer(arbre, DEVELOPPEMENT)
    return {
        "score": .35 * formation["score"] + .65 * developpement["score"],
        "entrainement": formation, "developpement": developpement,
    }


def produire_resultats(candidat, sortie):
    sortie.mkdir(parents=True, exist_ok=True)
    mesures, erreur = {}, ""
    try:
        a = lire_candidat(candidat)
        attendues = empreintes()
        mesures = mesurer_selection(a)
        if empreintes() != attendues:
            raise RuntimeError("Évaluateur modifié pendant l'exécution.")
    except (ValueError, OSError, RuntimeError) as exc:
        erreur = str(exc)
    ecrire(sortie / "metrics.json", {
        "combined_score": mesures.get("score", 0), "public": mesures,
        "private": {}, "extra_data": {"budget_reserve": sum(c.budget for c in (*ENTRAINEMENT, *DEVELOPPEMENT))},
        "text_feedback": erreur or "Récompenses natives et temps de résolution par épisode de sélection.",
    })
    ecrire(sortie / "correct.json", {"correct": not erreur, "error": erreur})
    return not erreur


def ecrire(chemin, d):
    chemin.write_text(json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def lancer_travailleur(candidat, sortie):
    # Le candidat reste une donnée, tandis que l'interprète est lancé sans les variables du compte.
    candidat, sortie = candidat.resolve(), sortie.resolve()
    code = "import sys; sys.path.insert(0, sys.argv.pop(1)); from entrainement.shinka_phase2 import principal; principal()"
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR", "PATH", "COMSPEC") if k in os.environ}
    env.update({"JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    with tempfile.TemporaryDirectory(prefix="politique-visuelle-") as dossier:
        env.update({"TEMP": dossier, "TMP": dossier})
        retour = subprocess.run([
            sys.executable, "-I", "-c", code, str(RACINE), "travailleur",
            "--program_path", str(candidat), "--results_dir", str(sortie),
        ], cwd=dossier, env=env, check=False, timeout=65)
    return retour.returncode


def aleatoire(rng, profondeur=0):
    if profondeur >= 3 or rng.random() < .44:
        return rng.choice(sorted(ACTIONS))
    if rng.random() < .45:
        return ["priorite", *(aleatoire(rng, profondeur + 1) for _ in range(rng.randint(2, 4)))]
    if rng.random() < .70:
        return ["si", rng.choice(sorted(CONDITIONS)), aleatoire(rng, profondeur + 1), aleatoire(rng, profondeur + 1)]
    return ["seuil_visites", rng.randint(1, 8), aleatoire(rng, profondeur + 1), aleatoire(rng, profondeur + 1)]


def genere_temoins(nombre, graine=614):
    rng = random.Random(graine)
    essais, connus = [AMORCE], {compiler(AMORCE)}
    while len(essais) < nombre:
        a = aleatoire(rng)
        try:
            calcule = compiler(a)
        except ValueError:
            continue
        if calcule not in connus:
            essais.append(a)
            connus.add(calcule)
    return essais


def comparer(archive):
    h = empreintes()
    sources = sorted(
        (p / "main.json" for p in archive.glob("gen_*") if p.name.removeprefix("gen_").isdigit()),
        key=lambda p: int(p.parent.name.removeprefix("gen_")),
    )
    if not sources:
        raise ValueError("Aucune génération Shinka dans l'archive.")
    shinka = []
    for p in sources:
        try:
            arbre = lire_candidat(p)
        except (ValueError, OSError):
            shinka.append({"generation": p.parent.name, "valide": False})
        else:
            shinka.append({"generation": p.parent.name, "valide": True, "politique": arbre, **mesurer_selection(arbre)})
    essais_aleatoires = [{"politique": p, **mesurer_selection(p)} for p in genere_temoins(len(sources))]
    m = max((p for p in shinka if p["valide"]), key=lambda p: p["score"])
    r = max(essais_aleatoires, key=lambda p: p["score"])
    # Verrouiller les politiques et les ablations avant d'ouvrir la validation.
    validation = {
        "shinka": evaluer(m["politique"], VALIDATION),
        "aleatoire": evaluer(r["politique"], VALIDATION),
        "reference_commune": evaluer(AMORCE, VALIDATION),
        "shinka_sans_memoire": evaluer(m["politique"], VALIDATION, memoire=False),
        "shinka_sans_acquisition": evaluer(m["politique"], VALIDATION, apprentissage=False),
    }
    if empreintes() != h:
        raise RuntimeError("Empreinte de l'évaluateur modifiée.")
    return {
        "budget_propositions_par_methode": len(sources),
        "budget_decisions_reserve_par_methode": len(sources) * sum(c.budget for c in (*ENTRAINEMENT, *DEVELOPPEMENT)),
        "empreintes": h, "recherche_shinka": shinka, "recherche_aleatoire": essais_aleatoires,
        "finalistes_arretes": {"shinka": m["politique"], "aleatoire": r["politique"], "reference_commune": AMORCE},
        "validation_native": validation,
    }


def principal():
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="mode", required=True)
    for nom in ("evaluate", "travailleur"):
        e = s.add_parser(nom)
        e.add_argument("--program_path", type=Path, required=True)
        e.add_argument("--results_dir", type=Path, required=True)
    c = s.add_parser("comparer")
    c.add_argument("--archive", type=Path, required=True)
    c.add_argument("--sortie", type=Path, required=True)
    a = p.parse_args()
    if a.mode == "evaluate":
        raise SystemExit(lancer_travailleur(a.program_path, a.results_dir))
    if a.mode == "travailleur":
        raise SystemExit(not produire_resultats(a.program_path, a.results_dir))
    r = comparer(a.archive)
    a.sortie.parent.mkdir(parents=True, exist_ok=True)
    ecrire(a.sortie, r)
    for nom, v in r["validation_native"].items():
        print(nom, round(v["score"], 5), v["reussites"], "/", len(v["episodes"]))


if __name__ == "__main__":
    principal()
