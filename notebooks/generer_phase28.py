"""Assemble the standalone Phase 28 agent and prepare its local offline notebook.

Arms: 28-core (27-final plus the coach's routing and spacing, the keys measured and translated, the marks on
panels), 28-full (28-core plus the measured API of the controllers, the HUD read by code and the transition
model of still screens), 28-final (the arm kept after the duel on real web games). Nothing is pushed anywhere.
"""
import argparse
import json
from pathlib import Path

from notebooks.generer_phase11 import RACINE11
from notebooks.generer_phase15b import aplatir15b
from notebooks.generer_phase20 import preparer_qualification_agent20
from notebooks.generer_phase22 import budget_gpu22
from notebooks.generer_phase27 import MOTEUR_A27, code27

MODULES28 = ("vision_api28.py", "phase28.py")
# what each arm switches on, over the loop of 27-final (controllers on, shield off)
BRAS28 = {"28-core": {"api": False, "echo": False}, "28-full": {"api": True, "echo": True}}
FINAL28 = "28-full"              # the arm 28-final stands for; set again after the duel on real web games


def code28(*, api=False, echo=False):
    source = code27(pilotes=True).rsplit("\nclass Agent(AgentPhase27):", 1)[0]
    source += "".join(aplatir15b(RACINE11/"agent"/nom, ("agent.",)) for nom in MODULES28)
    source += (
        "\nclass Agent(AgentPhase28):\n"
        "    def __init__(self, client=None):\n"
        f"        super().__init__(client, api={bool(api)!r}, echo={bool(echo)!r})\n"
    )
    compile(source, "phase28-agent.py", "exec")
    return source


def code_bras28(bras):
    return code28(**BRAS28[FINAL28 if bras == "28-final" else bras])


def preparer28(source, destination, revision):
    candidat = f"gga-phase28-qualif-{revision[:7]}"
    preparer_qualification_agent20(source, destination/candidat, revision, code_bras28("28-final"),
                                   racine=RACINE11, moteur=MOTEUR_A27, slug=candidat, phase="28")
    plan = {"notebooks": [candidat], "a_lancer": [], "soumissions": "Save & Run vert requis",
            "moteur": MOTEUR_A27["nom"], **budget_gpu22(108000, 0, qualifications=(900,))}
    (destination/"plan-gpu.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("revision")
    args = parser.parse_args()
    print(preparer28(args.source, args.destination, args.revision))
