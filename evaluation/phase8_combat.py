"""Banc phase 8 de sélection et confirmation, scores conservés côté juge."""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

from agent.candidat_phase6 import AgentPhase6
from agent.candidat_phase7 import AgentPhase7
from agent.candidat_phase8 import AgentPhase8
from evaluation.phase7_combat import evaluer

PROTOCOLE8 = Path(__file__).with_name("protocole_phase8.json")
STRATEGIES8 = {
    "champion": AgentPhase6, "phase7": AgentPhase7, "hasard": None, "tir_constant": None,
    **{s: (lambda s=s: AgentPhase8(strategie=s)) for s in (
        "impulsion", "deterministe", "thompson", "ucb", "ucb_actualise", "conservateur", "adaptatif")},
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gamedojo",type=Path,required=True)
    p.add_argument("--sortie",type=Path,required=True)
    p.add_argument("--lot",choices=("selection","confirmation"),default="selection")
    p.add_argument("--acteurs",nargs="+",choices=tuple(STRATEGIES8),required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.gamedojo.resolve()/"environments/games/prototype"))
    import bossbench
    protocole=json.loads(PROTOCOLE8.read_bytes())
    lot=protocole[a.lot+"_combat"]
    variantes={n:STRATEGIES8[n] for n in a.acteurs}
    resultats=evaluer(bossbench,lot["cas"],lot["graines"],lot["budget"],variantes)
    a.sortie.write_text(json.dumps({"lot":a.lot,"configuration":lot,"mode":"paquets natifs 200 ms, calcul entre pas",
                                    "resultats":resultats},indent=2,ensure_ascii=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
