"""Package the exact candidate, paired reference and private GGA harness."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

from evaluation.phase15a_gpu import MODEL15, WHEEL15
from notebooks.generer_phase14 import MODELE_INKLING14, RUNTIME_INKLING14
from notebooks.generer_phase15a import cellule15, extraire14b


def aplatir15b(fichier,prefixes=()):
    texte=Path(fichier).read_text(encoding="utf8")
    lignes=texte.splitlines()
    retirer=set()
    for n in ast.parse(texte).body:
        if isinstance(n,ast.ImportFrom) and (n.module or "").startswith(("__future__",*prefixes)):
            retirer.update(range(n.lineno,n.end_lineno+1))
        if (isinstance(n,ast.If) and isinstance(n.test,ast.Compare)
                and isinstance(n.test.left,ast.Name) and n.test.left.id=="__name__"
                and ast.literal_eval(n.test.comparators[0])=="__main__"):
            retirer.update(range(n.lineno,n.end_lineno+1))
    return "\n".join(l for i,l in enumerate(lignes,1) if i not in retirer)+"\n"


def preparer15b(source, qualif, destination, pins, revision, nature):
    m=json.loads((source/"kernel-metadata.json").read_bytes())
    n=json.loads((source/m["code_file"]).read_bytes())
    base={c["id"]:c for c in n["cells"]}
    slug="gga-phase15b-"+nature
    m.pop("id_no",None)
    m.update(id="matteobiyikli/"+slug,title=slug.replace("-"," "),code_file=slug+".ipynb",
             is_private=True,enable_internet=False)
    m["model_sources"]=[MODELE_INKLING14]+([] if nature=="replay" else [MODEL15])
    m["dataset_sources"]=list(dict.fromkeys([*m["dataset_sources"],*RUNTIME_INKLING14,WHEEL15]))
    m["kernel_sources"]=["matteobiyikli/gga-phase14a-diagnostic"] if nature=="replay" else []
    reference=extraire14b(qualif)
    code=reference+"\n"+"\n".join(aplatir15b("agent/"+f+".py",("agent.",))
                                  for f in ("autopilot15","phase15a","phase15b"))
    codes={"14b-27b":reference,"15b":code}
    hashes={k:hashlib.sha256(v.encode()).hexdigest() for k,v in codes.items()}
    for k,v in codes.items():
        compile(v,k+".py","exec")
    lanceur=aplatir15b("outils/phase14_gpu.py",("evaluation.","outils."))
    lanceur=lanceur.split("class SGLangDeux14",1)[0]+lanceur[lanceur.index("@contextmanager"):]
    lanceur=lanceur.split("def campagne14(",1)[0]
    blocs=("evaluation/score_public_phase13.py","evaluation/phase13_gpu.py","outils/tracer_html.py",
           "evaluation/phase14_banc.py","evaluation/phase15a_gpu.py","evaluation/phase15b_gpu.py")
    moteur="\n".join(aplatir15b(f,("agent.","evaluation.","outils.")) for f in blocs)
    prep=f"""module15=type(sys)("agent_fixe15b")
sys.modules[module15.__name__]=module15
exec(compile({code!r},"agent_fixe15b.py","exec"),module15.__dict__)
Architecte15,synthese15b=module15.Architecte15,module15.synthese15b
capacites13b,direction_commande15=module15.capacites13b,module15.direction_commande15
"""
    appel=f"campagne15b({revision!r},{hashes!r},{codes!r},{pins!r},Path('/kaggle/working'),{nature!r},debut15b)"
    n["cells"]=[cellule15("phase15-chrono","from time import monotonic\ndebut15b=monotonic()\n"),base["gga-setup"]]
    if nature=="banc":
        n["cells"].append(base["gga-phase13-chromium"])
    n["cells"].append(cellule15("gga-phase15b",lanceur+"\n"+moteur+"\n"+prep+appel+"\n"))
    for c in n["cells"]:
        c.update(outputs=[],execution_count=None)
    destination.mkdir(exist_ok=True,parents=True)
    for nom,val in ((m["code_file"],n),("kernel-metadata.json",m),("empreintes.json",{
            "revision":revision,"bras":hashes,"modeles":m["model_sources"],"nature":nature})):
        (destination/nom).write_text(json.dumps(val,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    return hashes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("reference",type=Path)
    p.add_argument("destination",type=Path)
    p.add_argument("manifest",type=Path)
    p.add_argument("revision")
    p.add_argument("nature",choices=("replay","banc","qualification"))
    a=p.parse_args()
    print(json.dumps(preparer15b(a.source,a.reference,a.destination,
                               json.loads(a.manifest.read_bytes()),a.revision,a.nature)))


if __name__=="__main__":
    main()
