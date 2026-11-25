"""Prepare a local Gemma 4 multimodal checkpoint for a measured PTQ experiment."""
from __future__ import annotations

import argparse, hashlib, json
from importlib.metadata import version
from pathlib import Path


def sha256_ptq(path):
    with path.open("rb") as flux:
        return hashlib.file_digest(flux,"sha256").hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True,help="Point de départ local Gemma 4 31B BF16")
    p.add_argument("--calibration",type=Path,required=True,help="JSONL local autorisé, un champ prompt par ligne")
    p.add_argument("--sortie",type=Path,required=True)
    p.add_argument("--scheme",choices=("NVFP4","FP8"),default="NVFP4")
    p.add_argument("--samples",type=int,default=32)
    a=p.parse_args()
    if a.sortie.exists() or not (a.model/"config.json").is_file() or a.samples<1:
        p.error("La sortie doit être neuve et le modèle local complet.")
    config=json.loads((a.model/"config.json").read_bytes())
    if config.get("quantization_config"):
        p.error("Employer les poids source BF16 et conserver leur empreinte.")
    prompts=[json.loads(ligne)["prompt"] for ligne in a.calibration.read_text(encoding="utf8").splitlines() if ligne.strip()]
    if len(prompts)<a.samples or any(not isinstance(t,str) or not t.strip() for t in prompts[:a.samples]):
        p.error("Le corpus doit fournir assez de prompts valides.")

    import torch
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from transformers import AutoProcessor, Gemma4ForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA est nécessaire pour la qualification du modèle quantifié.")
    if a.scheme=="NVFP4" and torch.cuda.get_device_capability()[0]<12:
        raise RuntimeError("Cette expérience NVFP4 vise la génération Blackwell de la RTX PRO 6000.")
    processeur=AutoProcessor.from_pretrained(a.model,local_files_only=True)
    modele=Gemma4ForConditionalGeneration.from_pretrained(a.model,local_files_only=True,
                                                          dtype=torch.bfloat16,device_map="auto")
    calibration=Dataset.from_dict({"text":prompts[:a.samples]})
    recette=QuantizationModifier(targets="Linear",scheme=a.scheme,
                                  ignore=["re:.*vision.*","re:.*audio.*","lm_head","re:.*embed.*"])
    oneshot(model=modele,processor=processeur,dataset=calibration,recipe=[recette],
            num_calibration_samples=a.samples,max_seq_length=2048)
    modele.save_pretrained(a.sortie,save_compressed=True)
    processeur.save_pretrained(a.sortie)
    metadonnees={"modele_config_sha256":sha256_ptq(a.model/"config.json"),
                 "calibration_sha256":sha256_ptq(a.calibration),"exemples":a.samples,"scheme":a.scheme,
                 "versions":{nom:version(nom) for nom in ("transformers","torch","llmcompressor","compressed-tensors")},
                 "fichiers":[{"nom":f.name,"sha256":sha256_ptq(f)} for f in sorted(a.sortie.iterdir()) if f.is_file()],
                 "qualification_jeu":False}
    (a.sortie/"provenance.json").write_text(json.dumps(metadonnees,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
