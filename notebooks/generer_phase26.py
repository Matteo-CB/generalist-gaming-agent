"""Assemble the standalone Phase 26A agent and prepare the local offline A20 notebooks.

Arms: 26a-core (deterministic perception, HUD reading, marks, transparent key translation, append-only
prompt, raw command language), 26a-macro (the same plus the servo verbs), 26a-final (the arm kept after the
first cycle). Nothing is pushed anywhere: the notebooks are written to a local folder.
"""
import argparse
import json
from pathlib import Path

from notebooks.generer_phase11 import RACINE11
from notebooks.generer_phase15b import aplatir15b
from notebooks.generer_phase20 import MOTEUR_A20, preparer_qualification_agent20
from notebooks.generer_phase21 import code21, preparer_qualification21
from notebooks.generer_phase22 import budget_gpu22


MODULES26 = ("perception25.py", "memoire25.py", "vision26.py", "hud_ocr26.py", "controle26.py", "phase26.py")
BRAS26 = {"26a-core": False, "26a-macro": True}
FINAL26 = "26a-macro"            # the arm 26a-final stands for


def code26(*, macros=True):
    source = code21()+"".join(aplatir15b(RACINE11/"agent"/nom, ("agent.",)) for nom in MODULES26)
    source += (
        "\nclass Agent(AgentPhase26):\n"
        "    def __init__(self, client=None):\n"
        f"        super().__init__(client, macros26={bool(macros)!r})\n"
    )
    compile(source, "phase26-agent.py", "exec")
    return source


def code_bras26(bras):
    return code26(macros=BRAS26[FINAL26 if bras == "26a-final" else bras])


def preparer26(source, destination, revision, *, promu=False):
    reference, candidat = "gga-phase21-qualif-2cf5d7d", f"gga-phase26a-qualif-{revision[:7]}"
    preparer_qualification21(source, destination/reference, "2cf5d7d", racine=RACINE11, slug=reference)
    preparer_qualification_agent20(source, destination/candidat, revision, code_bras26("26a-final"),
                                   racine=RACINE11, moteur=MOTEUR_A20, slug=candidat, phase="26")
    plan = {"notebooks": [reference, candidat], "a_lancer": [reference, candidat] if promu else [reference],
            "soumissions": "C07 et Save & Run vert requis",
            "lecteur_hud": "RapidOCR ONNX si le paquet rapidocr_onnxruntime est installe hors ligne, "
                           "sinon gabarits de chiffres (CPU pur, aucun telechargement)",
            **budget_gpu22(108000, 0, qualifications=(1080, 1080) if promu else (1080,))}
    (destination/"plan-gpu.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--promu", action="store_true")
    args = parser.parse_args()
    print(preparer26(args.source, args.destination, args.revision, promu=args.promu))
