"""Phase 30, step 0: the private qualification notebooks of the measurement mode "hidden games only".

An arm already rated (27-final, 29-candidat-e) is embedded unchanged and wrapped by agent/mesure30.py, which
leaves the four published sample games idle: the public score of such a notebook reads 12/16 of the arm's mean
over the hidden games. Nothing is pushed anywhere.
"""
import argparse
import json
from pathlib import Path

from notebooks.generer_phase11 import RACINE11
from notebooks.generer_phase15b import aplatir15b
from notebooks.generer_phase20 import preparer_qualification_agent20
from notebooks.generer_phase22 import budget_gpu22
from notebooks.generer_phase27 import MOTEUR_A27, code_bras27
from notebooks.generer_phase29 import code_bras29

# the arms the mode can wrap: name -> (source of the arm as it was rated, slug of the notebook)
BRAS30 = {"27-final": (lambda: code_bras27("27-final"), "27-final"),
          "29-candidat-e": (lambda: code_bras29("29-candidat-e"), "29-candidat-e")}


def code_caches30(bras):
    """The arm's source as rated, then the wrapper: the gateway loads the last name `Agent` of the file."""
    source = BRAS30[bras][0]()
    source += aplatir15b(RACINE11/"agent"/"mesure30.py", ("agent.",))
    source += "\nAgent = caches_seuls30(Agent)\n"
    compile(source, "phase30-agent.py", "exec")
    return source


def preparer30(source, destination, revision, bras):
    if bras not in BRAS30:
        raise ValueError("Unknown arm")
    candidat = f"gga-phase30-caches-{BRAS30[bras][1]}-{revision[:7]}"
    preparer_qualification_agent20(source, destination/candidat, revision, code_caches30(bras),
                                   racine=RACINE11, moteur=MOTEUR_A27, slug=candidat, phase="30")
    plan = {"notebooks": [candidat], "a_lancer": [], "soumissions": "Save & Run vert requis",
            "moteur": MOTEUR_A27["nom"], **budget_gpu22(108000, 0, qualifications=(900,))}
    (destination/"plan-gpu.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--bras", required=True, choices=sorted(BRAS30), help="the rated arm the notebook wraps")
    args = parser.parse_args()
    print(preparer30(args.source, args.destination, args.revision, args.bras))
