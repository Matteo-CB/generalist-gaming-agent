"""Measure the exact standalone source with the official SDK relay and 125B tokenizer."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import sys
from types import ModuleType

from PIL import Image

from evaluation.bench_hf_rtx6000 import write_json
from evaluation.validation_phase24 import mesurer_jetons, verifier_relais
from notebooks.generer_phase25 import code25


def requetes25(source):
    module=ModuleType("validation_assemblee25")
    sys.modules[module.__name__]=module
    exec(compile(source,"phase25-agent.py","exec"),module.__dict__)
    agent=module.Agent()
    image=Image.new("RGB",(1024,1024),(25,69,117))
    agent._configurer({"controls":"Mouse to aim. Arrows or WASD to move. Enter begins.",
                       "description":"Explore the visible terrain, collect resources and use the exit."},image)
    agent.etat="playing"
    agent.autonome_jusque=600.
    agent.memoire.integrer({"PLAN":"Reach the next area. Collect any missing tools first.",
                           "PHASE":"Gather the remaining resources.",
                           "SCORING":"Complete visible objectives.", "HUD":"score=10", "NEVER_DO":"Avoid visible hazards.",
                           "TEST":"tap Enter => inspect the next option"},1.)
    agent.images.append((39.55,image))
    agent.vues_coach.append((20.,image))
    agent.autopsie=(image,image,image)
    for role,raison,thinking,jetons in (("actor","",False,56),("route","",True,460),("coach","demarrage",True,420),
                                       ("coach","stagnation",True,420),("coach","mort",True,420),
                                       ("coach","veille",False,200)):
        messages,_=agent._messages(image,40.,role,raison=raison)
        yield role+" "+raison,thinking,jetons,messages


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sorties",type=Path)
    parser.add_argument("tokenizer",type=Path)
    parser.add_argument("--final",choices=("fast","full"))
    args=parser.parse_args()
    args.sorties.mkdir(parents=True,exist_ok=True)
    variantes=(("25-final",args.final=="full"),) if args.final else (("25-fast",False),("25-full",True))
    for nom,reflechi in variantes:
        source=code25(mode_reflechi=reflechi)
        jetons=mesurer_jetons(source,args.tokenizer,requetes=requetes25)
        relais=verifier_relais(source)
        assert jetons["marge_a20_min"]>=4000
        assert relais["ok"] and relais["parties_reconnues"]==32
        assert relais["tours"]==768
        write_json(args.sorties/f"{nom}-validation.json",{
            "source_sha256":sha256(source.encode()).hexdigest(),"jetons":jetons,"relais":relais})
        print(nom,jetons["marge_a20_min"],relais["actions_refusees"],flush=True)


if __name__=="__main__":
    main()
