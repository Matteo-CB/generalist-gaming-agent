"""Teste l'agent autonome via le relais gRPC local de la compétition."""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from evaluation.arenes import executer_arenes
from harnais_local.chargeur import RACINE, resoudre_donnees
from notebooks.generer_notebook import assembler_code_agent

GRAINES = (401, 409, 419, 431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499)
TOURS = 24


def mesurer_relais(*, candidat: bool, phase8_minimale: bool = False, code_agent: str | None = None) -> dict:
    """Fait passer 32 épisodes anonymes dans le serveur réel, sur 127.0.0.1."""
    if phase8_minimale and not candidat:
        raise ValueError("La Phase 8 minimale requiert le mode candidat.")
    resoudre_donnees()
    import grpc
    from gga.protocol import Action
    from kaggle_evaluation.core import base_gateway, relay
    from kaggle_evaluation.gga import gga_inference_server as inference

    debut = time.perf_counter()
    with (
        tempfile.TemporaryDirectory(prefix="validation-relais-") as temporaire,
        ThreadPoolExecutor(max_workers=1) as travailleurs,
    ):
        dossier = Path(temporaire)
        code = code_agent if code_agent is not None else assembler_code_agent(
            candidat=candidat,phase8_minimale=phase8_minimale,
            vision_reactive=phase8_minimale,navigation_visuelle=phase8_minimale)
        (dossier / "agent.py").write_text(code, encoding="utf-8")

        def definir_serveur_local(*fonctions):
            serveur = grpc.server(travailleurs, options=relay._grpc_channel_options(None))
            service = relay.KaggleEvaluationServiceServicer(fonctions)
            relay.kaggle_evaluation_grpc.add_KaggleEvaluationServiceServicer_to_server(service, serveur)
            return serveur, serveur.add_insecure_port("127.0.0.1:0")

        precedent = inference._agent
        with (
            patch.object(relay, "define_server", definir_serveur_local),
            patch.object(inference, "DEFAULT_SUBMISSION_DIR", dossier),
        ):
            serveur = inference.GGAInferenceServer()
        agent = inference._agent
        client = relay.Client(channel_address="127.0.0.1", port=serveur.port)
        client.endpoint_deadline_seconds = 90
        try:
            with patch.object(base_gateway, "IS_RERUN", False):
                serveur.serve()
            ping = client.send("predict", {"ping": True})
            if ping != {"ready": True}:
                raise RuntimeError(f"Réponse inattendue du relais au démarrage : {ping!r}.")
            demarrage_s = time.perf_counter() - debut

            class AgentDistant:
                def step(self, obs, outils) -> Action:
                    reponse = client.send("predict", {
                        "observation": asdict(obs), "tools": [asdict(outil) for outil in outils],
                    })
                    if "error" in reponse["meta"] or reponse["meta"].get("repli") == "invalide":
                        raise RuntimeError(f"Le serveur a remplacé une action : {reponse['meta']!r}.")
                    return Action(**reponse)

            bilan = asyncio.run(executer_arenes(GRAINES, TOURS, AgentDistant))
            parties = agent.index_partie
        finally:
            if client.channel is not None:
                client.channel.close()
            serveur.server.stop(0).wait(5)
            inference._agent = precedent
            if candidat and getattr(agent,"executant",None) is not None:
                agent.executant.shutdown(cancel_futures=True)

    return {
        "mode": "relais_grpc_local_synthetique",
        "version": "phase8-minimale" if phase8_minimale else ("candidat-visuel" if candidat else "v0"),
        "coach_actif": candidat and getattr(agent,"coach",getattr(agent,"vlm",None)) is not None,
        "graines": GRAINES,
        "tours_par_episode": TOURS,
        "demarrage_s": round(demarrage_s, 4),
        "parties_reconnues": parties,
        "ping": ping,
        "ok": bilan["actions_refusees"] == 0 and parties == len(bilan["episodes"])
        and bilan["latence_max_ms"] < 90_000 and demarrage_s < 900,
        **bilan,
        **({"compteurs_acteur": dict(agent.statistiques)} if hasattr(agent,"statistiques") else {}),
    }


def principal() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=("Dépendances du relais dans l'environnement de test : "
                "grpcio-tools, opentelemetry-api, pandas, polars, pyarrow, pydantic."),
    )
    parser.add_argument("--candidat", action="store_true", help="Teste le candidat au lieu de v0.")
    parser.add_argument("--phase8-minimale", action="store_true", help="Teste la Phase 8 minimale.")
    parser.add_argument("--sortie", type=Path, default=RACINE / "build" / "validation-relais.json")
    args = parser.parse_args()
    bilan = mesurer_relais(candidat=args.candidat or args.phase8_minimale, phase8_minimale=args.phase8_minimale)
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    args.sortie.write_text(json.dumps(bilan, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Relais {bilan['version']} : {bilan['parties_reconnues']} parties, {bilan['tours']} appels, "
          f"{bilan['actions_refusees']} refus, latence max={bilan['latence_max_ms']:.3f} ms.")
    if not bilan["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    principal()
