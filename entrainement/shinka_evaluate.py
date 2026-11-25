"""Protocole Shinka pour évaluer uniquement un document de politique JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent.reflexes_recherche import Politique
from entrainement.laboratoire import PALIERS, empreintes, evaluer, viable


def principal() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program_path", required=True, type=Path)
    parser.add_argument("--results_dir", required=True, type=Path)
    args = parser.parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    avant = empreintes()
    erreur = ""
    mesures = {}
    score = 0.0
    try:
        if args.program_path.suffix.lower() != ".json" or args.program_path.stat().st_size > 1024:
            raise ValueError("Seules les politiques déclaratives JSON de 1 Kio au plus sont interprétées.")
        p = Politique.lire(json.loads(args.program_path.read_text(encoding="utf-8")))
        mesures = evaluer(p, PALIERS["developpement"])
        if empreintes() != avant or not viable(mesures):
            raise RuntimeError("Évaluateur modifié ou politique invalide sur le développement.")
        score = mesures["moyenne"]
    except (OSError, ValueError, RuntimeError) as exc:
        erreur = str(exc)

    def ecrire(nom, donnees):
        (args.results_dir / nom).write_text(json.dumps(donnees, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    ecrire("metrics.json", {
        "combined_score": score, "public": {k: mesures[k] for k in ("moyenne", "echecs", "refus") if k in mesures},
        "private": {}, "extra_data": mesures, "text_feedback": erreur or "Épisodes de développement reproductibles.",
    })
    ecrire("correct.json", {"correct": not erreur, "error": erreur})
    if erreur:
        raise SystemExit(1)


if __name__ == "__main__":
    principal()
