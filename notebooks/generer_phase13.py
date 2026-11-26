"""Build private Phase 13 qualification and scored comparison notebooks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from notebooks.generer_phase10 import NAVIGATEUR10
from notebooks.generer_phase11 import agent_phase11_code, agent_phase12_code, corps11

REFERENCES13 = {
    "11c": "5fc51b1723de5d00a1bebe53aee90abc2825ae4f12a094b850f3ae0da9acb1d4",
    "12": "cd0cd2eb21e38254ab030c3cf9c6aca93c0cf11c5139f46fd74e5464899b8308",
}
TIMEOUT13 = {"banc": 3400, "qualification": 900}


def agent_phase13_code():
    code = agent_phase12_code()+"\n"+corps11("agent/phase13.py",("from agent.",))+"\nAgent = AgentPhase13\n"
    compile(code, "phase13-agent.py", "exec")
    return code


def agent_phase13b_code():
    code = agent_phase12_code()+"\n"+corps11("agent/phase13b.py",("from agent.",))+"\nAgent = AgentPhase13B\n"
    compile(code, "phase13b-agent.py", "exec")
    return code


def agent_phase13c_code():
    code = agent_phase13b_code()+"\n"+corps11("agent/phase13c.py",("from agent.",))+"\nAgent = AgentPhase13C\n"
    compile(code, "phase13c-agent.py", "exec")
    return code


def empreinte13(code):
    return hashlib.sha256(code.encode()).hexdigest()


def preparer13(source, sortie, slug, nature, revision, *, phase13b=False, phase13c=False):
    metadata = json.loads((source/"kernel-metadata.json").read_bytes())
    notebook = json.loads((source/metadata["code_file"]).read_bytes())
    anciennes = {c["id"]:c for c in notebook["cells"]}
    assert metadata["is_private"] and not metadata["enable_internet"]
    nom=slug.split("/",1)[1]
    metadata.pop("id_no",None)
    metadata.update(id=slug,title=nom.replace("-"," "),code_file=nom+".ipynb",
                    dataset_sources=list(dict.fromkeys([*metadata["dataset_sources"],
                                                       *(NAVIGATEUR10 if nature=="banc" else ())])))

    def cellule(nom,texte):
        compile(texte,nom+".py","exec")
        return dict(id=nom,cell_type="code",metadata={},outputs=[],execution_count=None,source=texte)

    serveur = anciennes["gga-phase11-sglang"]["source"]
    serveur = "".join(serveur).split("\nserveur11 = SGLangLocal11",1)[0]
    serveur += "\n"+corps11("outils/sglang_phase13.py",("from outils.",))
    serveur += ("\nserveur11 = SGLangLocal13(delai=780).demarrer()\n"
                "os.environ['GGA_PHASE11_BACKEND']='sglang'\n")
    phase="13c" if phase13c else ("13b" if phase13b else "13")
    code={"13":agent_phase13_code,"13b":agent_phase13b_code,"13c":agent_phase13c_code}[phase]()
    bilan={"revision":revision,"agent_sha256":empreinte13(code),"nature":nature,
           "timeout_s":TIMEOUT13[nature],"modele":metadata["model_sources"],"demarrage_limite_s":780,
           "phase":phase}
    notebook["cells"]=[anciennes["gga-setup"],cellule("gga-phase13-sglang",serveur)]
    if nature=="qualification":
        notebook["cells"] += [cellule("gga-agent",f"AGENT_CODE = {code!r}\n"),anciennes["gga-serve"]]
    else:
        nom_candidat = phase
        codes={"11c":agent_phase11_code(),"12":agent_phase12_code(),nom_candidat:code}
        assert {k:empreinte13(codes[k]) for k in REFERENCES13} == REFERENCES13
        sources={**REFERENCES13,"phase"+nom_candidat:bilan["agent_sha256"],"revision_phase"+nom_candidat:revision}
        bilan["comparaison"]=sources
        if "gga-phase11-chromium" in anciennes:
            navigateur=anciennes["gga-phase11-chromium"]["source"]
        else:
            navigateur=corps11("outils/navigateur_phase10.py")+"\ninstaller_navigateur10()\n"
        comparateur = (corps11("evaluation/score_public_phase13.py")+"\n"
                       +corps11("evaluation/phase13_gpu.py",("from evaluation.","from outils.")))
        options = ""
        if phase in {"13b","13c"}:
            comparateur += "\n"+corps11("evaluation/phase13b_gpu.py")
            if phase13c:
                comparateur += "\n"+corps11("evaluation/phase13c_gpu.py",("from evaluation.",))
            options = f", bras=('11c','12',{phase!r}), seuils=seuils{phase}, fichier='phase{phase}-gpu.json', lire_etages=True"
        notebook["cells"] += [cellule("gga-phase13-chromium","".join(navigateur)),
             cellule("gga-phase13-banc",comparateur
                     +f"\nbanc13({codes!r}, {sources!r}, serveur11, debut_demarrage, '/kaggle/working'{options})\n")]
    for c in notebook["cells"]:
        c.update(execution_count=None,outputs=[])
    sortie.mkdir(parents=True,exist_ok=True)
    for n,p in ((metadata["code_file"],notebook),("kernel-metadata.json",metadata)):
        brut=(json.dumps(p,ensure_ascii=False,indent=2)+"\n").encode()
        (sortie/n).write_bytes(brut)
        bilan[n]=hashlib.sha256(brut).hexdigest()
    (sortie/"empreintes.json").write_text(json.dumps(bilan,indent=2)+"\n",encoding="utf-8")
    return bilan


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--destination",type=Path,required=True)
    p.add_argument("--slug",required=True)
    p.add_argument("--type",choices=TIMEOUT13,required=True)
    p.add_argument("--revision",required=True)
    versions=p.add_mutually_exclusive_group()
    versions.add_argument("--phase13b",action="store_true")
    versions.add_argument("--phase13c",action="store_true")
    a=p.parse_args()
    print(json.dumps(preparer13(a.source,a.destination,a.slug,a.type,a.revision,phase13b=a.phase13b,phase13c=a.phase13c)))
