"""Offline GPU diagnostic orchestration for Phase 14A."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from evaluation.phase14_banc import banc14
from evaluation.phase14_architecte import evaluer_replay14
from outils.sglang_phase13 import SGLangLocal13


class SGLangDeux14(SGLangLocal13):
    def __init__(self, *, delai=780):
        super().__init__(delai=delai)
        self.log=self.log.with_name("phase14-sglang-deux.log")

    def _arguments(self, venv, cible, brouillon):
        args=super()._arguments(venv,cible,brouillon)
        args[args.index("--max-running-requests")+1]="2"
        return args


@contextmanager
def inkling14(empreintes, sortie, *, raisonner=None, delai=250):
    racine=Path("/kaggle/input")
    source=next(p for p in racine.rglob(empreintes["repertoire"]) if p.is_dir())
    poids=next(racine.rglob("Inkling-2-Mini-UD-Q4_K_XL.gguf"))
    projecteur=poids.with_name("mmproj-F16.gguf")
    if poids.stat().st_size!=17629760736 or projecteur.stat().st_size!=639348160:
        raise RuntimeError("Tailles du modèle Inkling divergentes")
    preuves={}
    for p in (poids,projecteur):
        with p.open("rb") as f:
            if f.read(4)!=b"GGUF":
                raise RuntimeError("En-tête GGUF invalide")
        preuves[p.name]=p.stat().st_size
    with tempfile.TemporaryDirectory(prefix="phase14-inkling-") as temp:
        dest=Path(temp)
        for nom,hache in empreintes["fichiers"].items():
            chemin=source/nom
            with chemin.open("rb") as f:
                if hashlib.file_digest(f,"sha256").hexdigest()!=hache:
                    raise RuntimeError(f"Empreinte runtime divergente: {nom}")
            shutil.copyfile(chemin,dest/nom)
        for nom,cible in empreintes["liens"].items():
            (dest/nom).symlink_to(cible)
        binaire=dest/"llama-server"
        binaire.chmod(0o755)
        env=os.environ.copy()
        env["LD_LIBRARY_PATH"]=os.pathsep.join((str(dest),"/usr/local/cuda/lib64",env.get("LD_LIBRARY_PATH","")))
        lk=[str(binaire),str(dest/"libggml-cuda.so"),str(dest/"libllama-server-impl.so")]
        def manquantes():
            r=subprocess.run(["ldd",*lk],check=False,capture_output=True,text=True,env=env,timeout=12)
            return {l.split()[0] for l in r.stdout.splitlines() if "=> not found" in l}
        for prefixe,lib in (("nvidia_cublas-13.1.1.3-","libcublas"),("nvidia_cuda_runtime-13.0.96-","libcudart")):
            if any(x.startswith(lib) for x in manquantes()):
                wheel=next(racine.rglob(prefixe+"*.whl"))
                with zipfile.ZipFile(wheel) as z:
                    for membre in z.namelist():
                        nom=Path(membre).name
                        if nom.startswith(lib) and ".so." in nom:
                            with z.open(membre) as src,(dest/nom).open("wb") as dst:
                                shutil.copyfileobj(src,dst)
        if libs:=manquantes():
            raise RuntimeError(f"Runtime Inkling incomplet: {sorted(libs)}")
        url="http://127.0.0.1:8891"
        op=build_opener(ProxyHandler({}))
        options=["--model",str(poids),"--mmproj",str(projecteur),"--alias","inkling",
                 "--host","127.0.0.1","--port","8891","--ctx-size","8192","--gpu-layers","all","--parallel","1",
                 "--flash-attn","on","--jinja","--no-webui"]
        if raisonner is not None:
            if type(raisonner) is not int or raisonner<1:
                raise ValueError("Inkling exige un budget de raisonnement positif.")
            options+=["--reasoning-budget",str(raisonner)]
        debut=time.monotonic()
        with (sortie/"phase14-inkling.log").open("w",encoding="utf8") as log:
            proc=subprocess.Popen([str(binaire),*options],env=env,cwd=dest,stdout=log,stderr=subprocess.STDOUT)
            try:
                while time.monotonic()-debut<delai:
                    if proc.poll() is not None:
                        raise RuntimeError(f"llama-server retour {proc.returncode}")
                    try:
                        with op.open(url+"/health",timeout=2) as reponse:
                            if reponse.status==200:
                                break
                    except OSError:
                        pass
                    time.sleep(.5)
                else:
                    raise TimeoutError("Inkling /health")
                vram=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True)
                yield url+"/v1/chat/completions",{"health_s":time.monotonic()-debut,"vram_mio":int(vram.splitlines()[0]),"fichiers":preuves}
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)


def campagne14(codes, hashes, revision, serveur, *, complet=False, rappel_seul=False, empreintes_inkling=None):
    sortie=Path("/kaggle/working")
    def rapport(nom,contenu):
        (sortie/(nom+".json")).write_text(json.dumps(contenu,ensure_ascii=False,indent=2),encoding="utf8")
    rapport("phase14-lanceur-un",{"revision":revision,"hashes":hashes,"health_s":serveur.demarrage_s,
                                 "mode":serveur.mode_actif,"ram":serveur.ram13})
    if complet:
        bras=("11c",) if rappel_seul else ("13c","11c")
        banc14({b:codes[b] for b in bras},sortie,bras=bras)
        return
    graine=18997
    base=("13c","sse","trail")
    essais={b:codes[b] for b in base}
    jeux=("asteroid_capitalist","cavebots","off_line")
    traces=tuple(("13c",j,graine) for j in jeux+("blarglike",))
    os.environ["GGA_PHASE14_COACH_PARALLEL"]="0"
    banc14(essais,sortie,jeux=jeux,graines=(graine,),bras=base,prefixe="phase14-pilote",
           traces=traces,captures=(("13c","asteroid_capitalist",graine),))
    banc14({"13c":codes["13c"]},sortie,jeux=("blarglike",),graines=(graine,),bras=("13c",),
           prefixe="phase14-trace",traces=traces,captures=(("13c","blarglike",graine),))
    ref=sortie/"phase14-pilote-agents/13c.py"
    spec=importlib.util.spec_from_file_location("reference14_replay",ref)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    global capacites13b,compiler13c
    capacites13b,compiler13c=module.capacites13b,module.compiler13c
    replays={"reflex":sortie/f"phase14-pilote-13c-asteroid_capitalist-{graine}-replay",
             "grid_bfs":sortie/f"phase14-trace-13c-blarglike-{graine}-replay"}

    def architecte(url, modele, thinking):
        return {p:evaluer_replay14(d,p,url,modele,thinking=thinking) for p,d in replays.items()}

    qwen=f"http://127.0.0.1:{serveur.PORT}/v1/chat/completions"
    qwen_resultat=architecte(qwen,"phase11-qwen",False)
    rapport("phase14-architecte-qwen",qwen_resultat)
    serveur.arreter()
    if empreintes_inkling:
        try:
            with inkling14(empreintes_inkling,sortie) as (url,mesures):
                rapport("phase14-architecte-inkling",{"demarrage":mesures,"resultats":architecte(url,"inkling",None)})
        except Exception as e:
            rapport("phase14-architecte-inkling",{"erreur":f"{type(e).__name__}: {e}"})
    try:
        withdeux=SGLangDeux14().demarrer()
        try:
            rapport("phase14-lanceur-deux",{"health_s":withdeux.demarrage_s,"mode":withdeux.mode_actif,"ram":withdeux.ram13})
            os.environ["GGA_PHASE14_COACH_PARALLEL"]="1"
            banc14({"sse":codes["sse"]},sortie,jeux=("asteroid_capitalist",),graines=(graine,),bras=("sse",),
                   prefixe="phase14-parallele")
        finally:
            withdeux.arreter()
    except Exception as exc:
        rapport("phase14-lanceur-deux",{"erreur":f"{type(exc).__name__}: {exc}"})
