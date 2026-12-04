"""Assemble the standalone Phase 25 and prepare the local offline A20 notebooks."""
import argparse
import json
from pathlib import Path

from notebooks.generer_phase11 import RACINE11
from notebooks.generer_phase15b import aplatir15b
from notebooks.generer_phase20 import MOTEUR_A20, preparer_qualification_agent20
from notebooks.generer_phase21 import code21, preparer_qualification21
from notebooks.generer_phase22 import budget_gpu22


def code25(*, mode_reflechi=True):
    modules = ("perception25.py", "memoire25.py", "phase25.py")
    source = code21() + "".join(aplatir15b(RACINE11/"agent"/nom, ("agent.",)) for nom in modules)
    source += (
        "\nclass Agent(AgentPhase25):\n"
        "    def __init__(self, client=None):\n"
        f"        super().__init__(client, mode_reflechi25={bool(mode_reflechi)!r})\n"
    )
    compile(source,"phase25-agent.py","exec")
    return source


def preparer25(source, destination, revision, *, mode_reflechi=True, promu=False):
    reference, candidat = "gga-phase21-qualif-2cf5d7d", f"gga-phase25-qualif-{revision[:7]}"
    preparer_qualification21(source,destination/reference,"2cf5d7d",racine=RACINE11,slug=reference)
    preparer_qualification_agent20(source,destination/candidat,revision,code25(mode_reflechi=mode_reflechi),
        racine=RACINE11,moteur=MOTEUR_A20,slug=candidat,phase="25")
    plan = {"disponibilite_cet":"2026-12-05T01:00:00+01:00","notebooks":[reference,candidat],
            "a_lancer":[reference,candidat] if promu else [reference],
            "soumissions":"C07 et Save & Run vert requis",
            **budget_gpu22(108000,0,qualifications=(1080,1080) if promu else (1080,))}
    (destination/"plan-gpu.json").write_text(json.dumps(plan,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return plan


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("revision")
    parser.add_argument("--fast",action="store_true")
    parser.add_argument("--promu",action="store_true")
    args=parser.parse_args()
    print(preparer25(args.source,args.destination,args.revision,mode_reflechi=not args.fast,promu=args.promu))
