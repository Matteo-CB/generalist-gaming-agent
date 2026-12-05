"""Assemble the standalone Phase 27 agent and prepare its local offline notebook.

Arms: 27-clean (the Phase 21 loop, the thinking coach with its conversation, the journal, the failure notes,
turns mode, the guarded coach command, tile worlds handed to the Phase 26B agent), 27-full (the same plus the
controllers written by the coach), 27-bouclier (27-full plus the shield: the shield did not pass its offline
replay gate, so it plays in no arm that is compared or sent, and this arm only counts what it would do),
27-natif (27-clean with the sampling the model's card gives for answers without thinking, kept as the measured
side of that comparison), 27-final (the arm kept after the duel on real web games). Nothing is pushed anywhere.
"""
import argparse
import json
from pathlib import Path

from notebooks.generer_phase11 import RACINE11
from notebooks.generer_phase15b import aplatir15b
from notebooks.generer_phase20 import MOTEUR_A20, preparer_qualification_agent20
from notebooks.generer_phase22 import budget_gpu22
from notebooks.generer_phase26b import code26b

MODULES27 = ("prolong27.py", "codepolicy27.py", "reflex27.py", "phase27.py")
# what each arm switches on: (controllers, shield, sampling of the player)
NATIF27 = {"temperature": .7, "top_p": .8, "top_k": 20, "presence_penalty": 1.5}
BRAS27 = {"27-clean": (False, False, None), "27-full": (True, False, None), "27-bouclier": (True, True, None),
          "27-natif": (False, False, NATIF27)}
FINAL27 = "27-full"              # the arm 27-final stands for, after the duel on real web games: with the
                                 # coach's controllers (never below 27-clean in any genre), the shield off
# The coach's conversation runs to tens of thousands of tokens: the context of the Phase 21 engine (8k) cannot
# hold it. Same weights, same wheels, same drafter; the thinking is kept from turn to turn by the template.
MOTEUR_A27 = {
    **MOTEUR_A20,
    "nom": "A27-w4a16-fp8ple-v253-frspec-64k",
    "remplacer": {**MOTEUR_A20["remplacer"], "--context-length": ["65536"], "--max-prefill-tokens": ["16384"]},
    "retirer": [*MOTEUR_A20["retirer"], "--enable-strict-thinking"],
    "ajouter": [*MOTEUR_A20["ajouter"], "--default-chat-template-kwargs", '{"preserve_thinking":true}'],
}


def code27(*, pilotes=False, bouclier=False, echantillon=None):
    source = code26b(outils=True).rsplit("\nclass Agent(AgentPhase26B):", 1)[0]
    source += "".join(aplatir15b(RACINE11/"agent"/nom, ("agent.",)) for nom in MODULES27)
    source += (
        "\nclass Agent(AgentPhase27):\n"
        "    def __init__(self, client=None):\n"
        f"        super().__init__(client, pilotes={bool(pilotes)!r}, bouclier={bool(bouclier)!r})\n"
        f"        self.client.echantillon = {dict(echantillon or {})!r}\n"
    )
    compile(source, "phase27-agent.py", "exec")
    return source


def code_bras27(bras):
    pilotes, bouclier, echantillon = BRAS27[FINAL27 if bras == "27-final" else bras]
    return code27(pilotes=pilotes, bouclier=bouclier, echantillon=echantillon)


def preparer27(source, destination, revision):
    candidat = f"gga-phase27-qualif-{revision[:7]}"
    preparer_qualification_agent20(source, destination/candidat, revision, code_bras27("27-final"),
                                   racine=RACINE11, moteur=MOTEUR_A27, slug=candidat, phase="27")
    plan = {"notebooks": [candidat], "a_lancer": [], "soumissions": "C07 et Save & Run vert requis",
            "moteur": MOTEUR_A27["nom"], **budget_gpu22(108000, 0, qualifications=(1080,))}
    (destination/"plan-gpu.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("revision")
    args = parser.parse_args()
    print(preparer27(args.source, args.destination, args.revision))
