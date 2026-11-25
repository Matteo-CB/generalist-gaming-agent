"""Utilise GEPA avec un proposeur local et un évaluateur de politiques déclaratives."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

from agent.reflexes_recherche import Politique
from entrainement.laboratoire import PALIERS, empreintes, evaluer, recombiner


def lancer(budget: int, graine: int) -> dict:
    from gepa import optimize
    from gepa.core.adapter import EvaluationBatch

    rng = random.Random(graine)
    essais = {}
    avant = empreintes()

    class Adaptateur:
        def evaluate(self, batch, candidate, capture_traces=False):
            p = Politique.lire(json.loads(candidate["controleur"]))
            sorties = []
            for famille, graine_episode, tours in batch:
                rapport = evaluer(p, ((famille,), (graine_episode,), tours))
                sorties.append(rapport["episodes"][0])
            essais.setdefault(p, []).extend(sorties)
            scores = [.88 * e["score"] + .12 * e["progression"] if not e["refus"] else 0.0 for e in sorties]
            return EvaluationBatch(outputs=sorties, scores=scores, trajectories=sorties if capture_traces else None)

        def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
            return {"controleur": [{"Inputs": e["famille"], "Feedback": e} for e in eval_batch.outputs]}

        def propose_new_texts(self, candidate, reflective_dataset, components_to_update):
            p = Politique.lire(json.loads(candidate["controleur"]))
            voisin = recombiner(rng, [p])
            return {"controleur": json.dumps(asdict(voisin), sort_keys=True)}

    def cas(nom):
        familles, graines, tours = PALIERS[nom]
        return [(f, g, tours) for f in familles for g in graines]

    resultat = optimize(
        seed_candidate={"controleur": json.dumps(asdict(Politique()), sort_keys=True)},
        trainset=cas("entrainement"), valset=cas("developpement"), adapter=Adaptateur(),
        max_metric_calls=budget, seed=graine, reflection_minibatch_size=2,
        skip_perfect_score=False, display_progress_bar=False, track_best_outputs=False,
    )
    if empreintes() != avant:
        raise RuntimeError("Évaluateur modifié entre les mesures.")
    return {
        "mode": "gepa_local_sans_service_externe", "sources_sha256": avant,
        "appel_budget": budget, "appels_effectifs": resultat.total_metric_calls, "graine": graine,
        "gagnant_developpement": json.loads(resultat.best_candidate["controleur"]),
        "politiques_testees": [{"politique": asdict(p), "episodes": episodes} for p, episodes in essais.items()],
        "scores_gepa_developpement": resultat.val_aggregate_scores, "parents_gepa": resultat.parents,
    }


def principal() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=48)
    parser.add_argument("--graine", type=int, default=804)
    parser.add_argument("--sortie", required=True, type=Path)
    args = parser.parse_args()
    if not 12 <= args.budget <= 120:
        parser.error("Le budget doit être compris entre 12 et 120 appels.")
    rapport = lancer(args.budget, args.graine)
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    args.sortie.write_text(json.dumps(rapport, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(rapport["appels_effectifs"], "appels", len(rapport["politiques_testees"]), "politiques testées")


if __name__ == "__main__":
    principal()
