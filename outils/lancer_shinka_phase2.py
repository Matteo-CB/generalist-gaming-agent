"""Lance une expérience Shinka locale avec des propositions de politiques bornées."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from agent.competences_visuelles import ACTIONS, CONDITIONS
from entrainement.shinka_phase2 import AMORCE, RACINE


def grammaire(phase3=False):
    """Encadre les arbres proposés dans le format de réécriture de Shinka."""
    def litteral(chaine):
        return json.dumps(chaine, ensure_ascii=True)

    prefixe = "<NAME>\npolitique\n</NAME>\n<DESCRIPTION>\nStructure conditionnelle.\n</DESCRIPTION>\n<CODE>\n"
    prefixe += "```json\n"
    suffixe = "\n```\n</CODE>"
    lignes = [f"root ::= {litteral(prefixe)} n0 {litteral(suffixe)}"]
    def priorite(arguments):
        return litteral('["priorite", ') + " " + arguments + " " + litteral("]")
    def si(enfants):
        return " ".join((litteral('["si", '), "cond", litteral(", "), enfants, litteral("]")))
    def trois(enfant):
        return f'{enfant} ", " {enfant}'
    seuil = " ".join((litteral('["seuil_visites", '), "[1-8]", litteral(", "), trois("n1"), litteral("]")))
    lignes.append(f'n0 ::= leaf | {priorite(trois("n1") + ' (", " n1)? (", " leaf)?')} | {si(trois("n1"))} | {seuil}')
    lignes.append(f'n1 ::= leaf | {priorite(trois("n2") + ' (", " leaf)?')} | {si(trois("n2"))}')
    lignes.append(f'n2 ::= leaf | {priorite(trois("leaf"))} | {si(trois("leaf"))}')
    feuilles, gardes = ACTIONS, CONDITIONS
    if phase3:
        from agent.competences_spatiales import FEUILLES, GARDES

        feuilles, gardes = FEUILLES, GARDES
        for n, enfant in enumerate(("n1", "n2", "leaf"), 1):
            phase = " ".join((litteral('["phase", '), "cond", litteral(", "), trois(enfant), litteral("]")))
            lignes[n] += " | " + phase
        engagement = " ".join((litteral('["engager", '), "[1-8]", litteral(", "), trois("n1"), litteral("]")))
        lignes[1] += " | " + engagement
    lignes.append("leaf ::= " + " | ".join(litteral(json.dumps(t)) for t in sorted(feuilles)))
    lignes.append("cond ::= " + " | ".join(litteral(json.dumps(t)) for t in sorted(gardes)))
    return "\n".join(lignes) + "\n"


def grammaire_affordances():
    from agent.affordances_spatiales import OPERATIONS, SIGNES

    def symbole(texte):
        return json.dumps(texte, ensure_ascii=True)

    debut = '<NAME>\ncontroleur\n</NAME>\n<DESCRIPTION>\nSélection contextuelle.\n</DESCRIPTION>\n<CODE>\n```json\n'
    fin = "\n```\n</CODE>"
    lignes = [f"root ::= {symbole(debut)} n0 {symbole(fin)}"]
    lignes.append("leaf ::= " + " | ".join(symbole(json.dumps(x)) for x in sorted(OPERATIONS)))
    lignes.append("test ::= " + " | ".join(symbole(json.dumps(x)) for x in sorted(SIGNES)))
    separateur = symbole(", ")
    debut_cascade, debut_si, crochet = symbole('["cascade", '), symbole('["si", '), symbole("]")
    for niveau, enfant in enumerate(("n1", "n2", "leaf")):
        cascade = f"{debut_cascade} {enfant} {separateur} {enfant} ({separateur} {enfant}){{0,4}} {crochet}"
        branche = f"{debut_si} test {separateur} {enfant} {separateur} {enfant} {crochet}"
        lignes.append(f"n{niveau} ::= leaf | {cascade} | {branche}")
    return "\n".join(lignes) + "\n"


MISSION = (
    "Replace the JSON policy tree between the evolution markers. Use first-applicable priority, if/else, or a visit-count threshold. "
    "but targets a goal; objet routes to the target item; cle acquires a key; porte opens a reachable door. "
    "obstacle picks up objects blocking a door, deposer frees inventory, acquis uses a confirmed skill, "
    "explorer seeks new poses, and tourner rotates. Use observation and feedback to choose the ordering. "
    "The score rewards successful native episodes and earlier completion. The agent sees only its observations."
)


def attendre(base: str, proc):
    limite = time.monotonic() + 45
    while time.monotonic() < limite and proc.poll() is None:
        try:
            with urllib.request.urlopen(base + "/health", timeout=.7):
                return
        except OSError:
            time.sleep(.3)
    raise RuntimeError("Le serveur local du proposeur n'est pas disponible.")


def lancer(args):
    os.environ["SHINKA_PRICING_MODE"] = "offline"
    sys.path.insert(0, str(args.shinka_source.resolve(strict=True)))
    from shinka.core import EvolutionConfig, ShinkaEvolveRunner
    from shinka.database import DatabaseConfig
    from shinka.launch import LocalJobConfig

    travail = args.travail.resolve()
    tache = travail / "tache"
    sorties = travail / "campagne"
    tache.mkdir(parents=True, exist_ok=True)
    evaluation = tache / "evaluate.py"
    module = "entrainement.shinka_phase2"
    amorce, mission = AMORCE, MISSION
    if args.phase3:
        from entrainement.shinka_phase3 import AMORCE as amorce_spatiale

        module, amorce = "entrainement.shinka_phase3", amorce_spatiale
        mission += (
            " New algorithms: frontiere seeks viewpoints that reveal unknown cells; paire retrieves a matching cue; "
            "abri drops objects away from narrow passages. Use phase to latch a condition, followed by different actions. "
            "Use engager to execute one branch for a limited number of steps before the fallback. "
            "Keep goal, inventory, and exploration behavior. Preserve effective actions while reordering the algorithm."
        )
    if args.phase4:
        from agent.affordances_spatiales import SELECTION

        module, amorce = "entrainement.shinka_phase4", SELECTION
        mission = (
            "Write the JSON controller that chooses between observed effects and graph planning. "
            "cascade executes the first applicable branch. si selects a branch with one contextual test. "
            "objectif_direct attempts retrieval and records when the episode continues, invalidating the object. "
            "deposer_objet_invalide predicts positions to deposit a disproven object without blocking reachability. "
            "dependances plans along the observed affordance graph. explorer seeks unseen poses. "
            "memoire runs the original broad planner. Tests are objet_infirme, mains_occupees, passage_observe "
            "for a closed passage, and stagnation. Maximize native score under the fixed decision budget."
        )
    evaluation.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(RACINE)!r})\n"
        f"from {module} import principal\n"
        "sys.argv.insert(1, 'evaluate')\n"
        "principal()\n",
        encoding="utf-8",
    )
    initial = tache / "initial.json"
    initial.write_text(f"EVOLVE-BLOCK-START\n{json.dumps(amorce)}\nEVOLVE-BLOCK-END\n", encoding="utf-8")
    limites = tache / "politique.gbnf"
    limites.write_text(grammaire_affordances() if args.phase4 else grammaire(args.phase3), encoding="utf-8")

    with socket.socket() as local:
        local.bind(("127.0.0.1", 0))
        port = local.getsockname()[1]
    adresse = f"http://127.0.0.1:{port}"
    with (tache / "serveur.log").open("wb") as journal:
        opts = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        proc = subprocess.Popen([
            str(args.serveur.resolve(strict=True)), "-m", str(args.modele.resolve(strict=True)), "--alias", "coder",
            "--host", "127.0.0.1", "--port", str(port), "-c", "4096", "-ngl", str(args.couches_gpu),
            "-t", "5", "--parallel", "1", "--grammar-file", str(limites),
        ], stdout=journal, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **opts)
        try:
            attendre(adresse, proc)
            evolution = EvolutionConfig(
                num_generations=args.candidats, init_program_path=str(initial), language="json",
                results_dir=str(sorties), task_sys_msg=mission, llm_models=[f"local/coder@{adresse}/v1"],
                llm_dynamic_selection=None, embedding_model=None, meta_rec_interval=None, meta_llm_models=None,
                patch_types=["full"], patch_type_probs=[1.0], max_patch_attempts=1, max_patch_resamples=1,
                max_novelty_attempts=1, llm_kwargs={"temperatures": [.7, 1.0], "max_tokens": 360},
            )
            job = LocalJobConfig(
                eval_program_path=str(evaluation), python_executable=str(args.python_evaluation.resolve(strict=True)),
                time="00:01:15",
            )
            db = DatabaseConfig(num_islands=1, archive_size=12, num_archive_inspirations=1)
            ShinkaEvolveRunner(
                evo_config=evolution, job_config=job, db_config=db,
                max_evaluation_jobs=1, max_proposal_jobs=1, max_db_workers=1,
            ).run()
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
    for n in ("shinka-source", "python-evaluation", "serveur", "modele", "travail"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--candidats", type=int, default=8)
    p.add_argument("--couches-gpu", type=int, default=99)
    phases = p.add_mutually_exclusive_group()
    phases.add_argument("--phase3", action="store_true", help="Utilise les programmes spatiaux à mémoire persistante.")
    phases.add_argument("--phase4", action="store_true", help="Évolue la sélection contextuelle des affordances.")
    args = p.parse_args()
    if not 2 <= args.candidats <= 32 or not 0 <= args.couches_gpu <= 999:
        p.error("Prévoir 2 à 32 candidats et entre 0 et 999 couches GPU.")
    lancer(args)


if __name__ == "__main__":
    principal()
