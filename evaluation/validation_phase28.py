"""Measure the exact standalone Phase 28 sources with the official SDK relay and the 125B tokenizer.

Before any GPU is paid for: every action the agent sends is one the official relay accepts (32 games, 768
decisions), and its largest requests fit the engine (the player's in 8k, the coach's conversation in the 64k
context, a cut included). The largest requests are found as Phase 27's were, on the assembled source.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

from evaluation.bench_hf_rtx6000 import write_json
from evaluation.validation_phase24 import verifier_relais
from evaluation.validation_phase27 import CONTEXTE27, jetons27
from notebooks.generer_phase27 import MOTEUR_A27
from notebooks.generer_phase28 import BRAS28, code_bras28


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sorties", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--bras", nargs="*", default=[*BRAS28, "28-final"])
    args = parser.parse_args()
    args.sorties.mkdir(parents=True, exist_ok=True)
    from agent.phase27 import CONVO_COUPE27
    for nom in args.bras:
        source = code_bras28(nom)
        jetons = jetons27(source, args.tokenizer, CONVO_COUPE27)
        relais = verifier_relais(source)
        assert jetons["marge_acteur_8k"] >= 4000 and jetons["marge_coach"] >= 4000, jetons
        assert relais["ok"] and relais["parties_reconnues"] == 32 and relais["tours"] == 768
        assert relais["actions_refusees"] == 0
        write_json(args.sorties/f"{nom}-validation.json", {
            "source_sha256": sha256(source.encode()).hexdigest(), "moteur": MOTEUR_A27["nom"], "contexte": CONTEXTE27,
            "jetons": jetons, "relais": relais})
        print(nom, jetons["acteur_total"], jetons["marge_acteur_8k"], jetons["coach_tour_max"], jetons["marge_coach"],
              relais["parties_reconnues"], relais["tours"], relais["actions_refusees"], flush=True)


if __name__ == "__main__":
    main()
