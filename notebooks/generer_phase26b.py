"""Assemble the standalone Phase 26B agent and prepare its local offline A20 notebook.

Arms: 26b-grid (Phase 26A plus the tile worlds, the verified transactions, the platform guard and the
event-driven strategist), 26b-full (the same plus the sandboxed tools: simulators, scripts, the archive of
states), 26b-final (the arm kept after the first cycle). Nothing is pushed anywhere.
"""
import argparse
import json
from pathlib import Path

from notebooks.generer_phase11 import RACINE11
from notebooks.generer_phase15b import aplatir15b
from notebooks.generer_phase20 import MOTEUR_A20, preparer_qualification_agent20
from notebooks.generer_phase21 import code21
from notebooks.generer_phase22 import budget_gpu22
from notebooks.generer_phase26 import MODULES26

MODULES26B = (*MODULES26, "grille26.py", "repl26.py", "phase26b.py")
BRAS26B = {"26b-grid": False, "26b-full": True}
FINAL26B = "26b-full"            # the arm 26b-final stands for: the winner of the first cycle


def code26b(*, outils=False):
    source = code21()+"".join(aplatir15b(RACINE11/"agent"/nom, ("agent.",)) for nom in MODULES26B
                              if (RACINE11/"agent"/nom).is_file())
    source += (
        "\nclass Agent(AgentPhase26B):\n"
        "    def __init__(self, client=None):\n"
        f"        super().__init__(client, macros26=True, outils26b={bool(outils)!r})\n"
    )
    compile(source, "phase26b-agent.py", "exec")
    return source


def code_bras26b(bras):
    return code26b(outils=BRAS26B[FINAL26B if bras == "26b-final" else bras])


def preparer26b(source, destination, revision):
    candidat = f"gga-phase26b-qualif-{revision[:7]}"
    preparer_qualification_agent20(source, destination/candidat, revision, code_bras26b("26b-final"),
                                   racine=RACINE11, moteur=MOTEUR_A20, slug=candidat, phase="26")
    plan = {"notebooks": [candidat], "a_lancer": [], "soumissions": "C07 et Save & Run vert requis",
            "lecteur_hud": "RapidOCR ONNX si le paquet rapidocr_onnxruntime est installe hors ligne, "
                           "sinon gabarits de chiffres (CPU pur, aucun telechargement)",
            **budget_gpu22(108000, 0, qualifications=(1080,))}
    (destination/"plan-gpu.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("revision")
    args = parser.parse_args()
    print(preparer26b(args.source, args.destination, args.revision))
