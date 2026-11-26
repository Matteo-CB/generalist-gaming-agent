"""Assemble les notebooks privés Phase 11 depuis les sources du dépôt."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

from notebooks.generer_notebook import _corps_module
from notebooks.generer_phase10 import assembler_phase10, DATASETS10, MODELES10, NAVIGATEUR10
from outils.sglang_phase11 import DELAI_PHASE11


RACINE11 = Path(__file__).resolve().parents[1]
FP8PLE11 = "dfranzen/albucino-qwen3.8-flash-next-w4a16-fp8ple/Transformers/default/1"
# À passer à « kaggle kernels push --timeout », qui fixe aussi le timeout Papermill.
TIMEOUT_NOTEBOOK11 = {"banc": 1320, "qualification": 900, "probe": 900}


def corps11(chemin, imports=()):
    texte = (RACINE11/chemin).read_text(encoding="utf-8")
    lignes=texte.splitlines()
    ignores=set()
    for instruction in ast.parse(texte).body:
        if lignes[instruction.lineno-1].startswith(("from __future__ import ", *imports)):
            ignores.update(range(instruction.lineno,instruction.end_lineno+1))
    return "\n".join(l for i,l in enumerate(lignes,1) if i not in ignores)


def agent_phase11_code():
    blocs = [assembler_phase10(), corps11("agent/phase11.py", ("from agent.",)), "Agent = AgentPhase11"]
    resultat = "\n\n".join(blocs) + "\n"
    compile(resultat,"phase11-agent.py","exec")
    return resultat


def agent_phase12_code():
    code = agent_phase11_code() + "\n" + corps11("agent/phase12.py", ("from agent.",))
    code += "\n\nAgent = AgentPhase12\n"
    compile(code,"phase12-agent.py","exec")
    return code


def preparer11(source, sortie, slug, type_run, *, sans_mtp=False, montage_direct=False,
               fp8ple=False, revision=None, delai=DELAI_PHASE11, diagnostic_immediat=False,
               phase=11):
    if not 1 <= delai <= DELAI_PHASE11 or (type_run=="qualification" and (
            delai != DELAI_PHASE11 or diagnostic_immediat)):
        raise ValueError("La qualification utilise le délai standard et les CUDA Graphs.")
    metadata = json.loads((source/"kernel-metadata.json").read_bytes())
    notebook = json.loads((source/metadata["code_file"]).read_bytes())
    originales = {c["id"]: c for c in notebook["cells"]}
    assert metadata["is_private"] and metadata["enable_internet"] is False
    metadata.pop("id_no",None)
    nom=slug.split("/",1)[1]
    metadata.update(id=slug,title=nom.replace("-"," "),code_file=nom+".ipynb",
                    dataset_sources=[*DATASETS10, *(NAVIGATEUR10 if type_run=="banc" else ())],
                    model_sources=[FP8PLE11 if fp8ple else MODELES10["qwen"],
                                   *([MODELES10["draft"]] if not sans_mtp else [])])

    def cellule(identifiant, code):
        compile(code, identifiant+".py","exec")
        return dict(id=identifiant,cell_type="code",metadata={},outputs=[],execution_count=None,source=code)

    notebook["cells"]=[originales["gga-setup"]]
    serveur=(RACINE11/"outils/sglang_phase10.py").read_text(encoding="utf-8")
    serveur+="\n"+corps11("outils/sglang_phase11.py",("from outils.",))
    serveur+=(f"\nserveur11 = SGLangLocal11(delai={delai}, mtp={not sans_mtp!r}, "
              f"poids_locaux={not montage_direct!r}, fp8ple={fp8ple!r}, "
              f"diagnostic_immediat={diagnostic_immediat!r}).demarrer()\n")
    serveur+="os.environ['GGA_PHASE11_BACKEND']='sglang'\n"
    notebook["cells"].append(cellule("gga-phase11-sglang",serveur))
    code=None
    if type_run == "probe":
        notebook["cells"].append(cellule("gga-phase11-probe",corps11("evaluation/phase11_sonde.py")))
    else:
        code=agent_phase12_code() if phase==12 else agent_phase11_code()
        if type_run == "qualification":
            notebook["cells"] += [cellule("gga-agent",f"AGENT_CODE = {code!r}\n"), originales["gga-serve"]]
        else:
            navigateur=(RACINE11/"outils/navigateur_phase10.py").read_text(encoding="utf-8")
            notebook["cells"].append(cellule("gga-phase11-chromium",navigateur+"\ninstaller_navigateur10()\n"))
            notebook["cells"].append(cellule("gga-phase11-banc",code+"\n"+corps11(
                "evaluation/phase11_gpu_cellule.py",("from outils.",))))
    for c in notebook["cells"]:
        c.update(execution_count=None,outputs=[])
    sortie.mkdir(parents=True,exist_ok=True)
    preuve={"revision":revision,"type":type_run,"mtp":not sans_mtp,"poids_locaux":not montage_direct,
            "phase":phase,
               "fp8ple":fp8ple,"budget_demarrage_s":delai,"diagnostic_immediat":diagnostic_immediat,
            "timeout_kaggle_s":TIMEOUT_NOTEBOOK11[type_run],
            "agent_sha256":hashlib.sha256(code.encode()).hexdigest() if code else None,
            "modeles":metadata["model_sources"]}
    for n, valeur in ((metadata["code_file"],notebook),("kernel-metadata.json",metadata)):
        contenu=(json.dumps(valeur,ensure_ascii=False,indent=2)+"\n").encode()
        (sortie/n).write_bytes(contenu)
        preuve[n]=hashlib.sha256(contenu).hexdigest()
    (sortie/"empreintes.json").write_text(json.dumps(preuve,indent=2)+"\n",encoding="utf-8")
    return preuve


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--destination",type=Path,required=True)
    p.add_argument("--slug",required=True)
    p.add_argument("--type",choices=("probe","banc","qualification"),required=True)
    p.add_argument("--sans-mtp",action="store_true")
    p.add_argument("--montage-direct",action="store_true")
    p.add_argument("--fp8ple",action="store_true")
    p.add_argument("--diagnostic-demarrage",type=int,default=DELAI_PHASE11)
    p.add_argument("--diagnostic-sans-graph",action="store_true")
    p.add_argument("--revision")
    p.add_argument("--phase",type=int,choices=(11,12),default=11)
    a=p.parse_args()
    print(json.dumps(preparer11(a.source,a.destination,a.slug,a.type,
                                sans_mtp=a.sans_mtp,montage_direct=a.montage_direct,
                                fp8ple=a.fp8ple,revision=a.revision,delai=a.diagnostic_demarrage,
                                diagnostic_immediat=a.diagnostic_sans_graph,phase=a.phase)))


if __name__=="__main__":
    main()
