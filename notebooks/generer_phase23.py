"""Assemble the qualification and exact standalone source of each Phase 23 arm."""
import argparse
import json
from pathlib import Path

from notebooks.generer_phase11 import RACINE11
from notebooks.generer_phase15b import aplatir15b
from notebooks.generer_phase20 import preparer_qualification_agent20
from notebooks.generer_phase21 import preparer_qualification21
from notebooks.generer_phase22 import MOTEUR_SUR22, budget_gpu22, code22


def code23(micro=False, *, final=False):
    code = code22() + aplatir15b(RACINE11/"agent/phase23.py", ("agent.",))
    classe = "AgentPhase23Final" if final else "AgentPhase23"
    if final:
        code += aplatir15b(RACINE11/"agent/final23.py", ("agent.",))
    code += (f"\nclass Agent({classe}):\n    def __init__(self, client=None):\n"
             f"        super().__init__(client, micro={bool(micro)!r})\n")
    compile(code, "phase23-agent.py", "exec")
    return code


def preparer23(source, destination, revision, profils):
    destination.mkdir(parents=True, exist_ok=True)
    reference = "gga-phase21-qualif-2cf5d7d"
    preparer_qualification21(source, destination/reference, "2cf5d7d",
                             racine=RACINE11, slug=reference)
    notebooks = [reference]
    for profil in profils:
        slug = f"gga-phase23-qualif-{revision[:7]}" if profil=="final" else f"gga-phase23-{profil}-qualif-{revision[:7]}"
        preparer_qualification_agent20(source, destination/slug, revision, code23(profil=="micro",final=profil=="final"),
                                        racine=RACINE11, moteur=MOTEUR_SUR22, slug=slug, phase="23")
        notebooks.append(slug)
    bilan = {
        "disponibilite_cet": "2026-12-05T01:00:00+01:00",
        "notebooks": notebooks, "soumissions": "C07 et Save & Run vert requis",
        **budget_gpu22(108000, 0, qualifications=(1080,)*len(notebooks)),
    }
    (destination/"plan-gpu.json").write_text(json.dumps(bilan, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return bilan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("revision")
    parser.add_argument("profils", choices=("direct", "micro", "final"), nargs="+")
    args = parser.parse_args()
    print(preparer23(args.source, args.destination, args.revision, args.profils))
