"""Generate the exact standalone Phase 24 source and two local qualification notebooks."""
import argparse
import json
from pathlib import Path

from notebooks.generer_phase11 import RACINE11
from notebooks.generer_phase15b import aplatir15b
from notebooks.generer_phase20 import MOTEUR_A20, preparer_qualification_agent20
from notebooks.generer_phase21 import preparer_qualification21
from notebooks.generer_phase22 import budget_gpu22
from notebooks.generer_phase23 import code23

MOTEUR_A24 = {
    **MOTEUR_A20,
    "nom": "A24-w4a16-fp8ple-v253-frspec-16k",
    "remplacer": {**MOTEUR_A20["remplacer"], "--context-length": ["16384"]},
}
PROFILS24 = {"a20": MOTEUR_A20, "a24": MOTEUR_A24}


def code24(*, memoire_visuelle_blocs=False, final=False):
    code = code23(final=True) + aplatir15b(RACINE11/"agent/phase24.py", ("agent.",))
    if final:
        code += aplatir15b(RACINE11/"agent/final24.py", ("agent.",))
    base = "AgentPhase24Final" if final else "AgentPhase24"
    code += (f"\nclass Agent({base}):\n    def __init__(self, client=None):\n"
             f"        super().__init__(client, memoire_visuelle_blocs={bool(memoire_visuelle_blocs)!r})\n")
    compile(code, "phase24-agent.py", "exec")
    return code


def preparer24(source, destination, revision, profil, *, memoire_visuelle_blocs=False):
    destination.mkdir(parents=True, exist_ok=True)
    reference = "gga-phase21-qualif-2cf5d7d"
    candidat = f"gga-phase24-qualif-{revision[:7]}"
    preparer_qualification21(source, destination/reference, "2cf5d7d", racine=RACINE11, slug=reference)
    preparer_qualification_agent20(
        source, destination/candidat, revision, code24(memoire_visuelle_blocs=memoire_visuelle_blocs,final=True),
        racine=RACINE11, moteur=PROFILS24[profil], slug=candidat, phase="24",
    )
    plan = {
        "disponibilite_cet": "2026-12-05T01:00:00+01:00",
        "notebooks": [reference, candidat], "profil_candidat": profil,
        "soumissions": "C07 et Save & Run vert requis",
        **budget_gpu22(108000, 0, qualifications=(1080, 1080)),
    }
    (destination/"plan-gpu.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--profil", choices=PROFILS24, required=True)
    parser.add_argument("--multi", action="store_true")
    args = parser.parse_args()
    print(preparer24(args.source, args.destination, args.revision, args.profil, memoire_visuelle_blocs=args.multi))
