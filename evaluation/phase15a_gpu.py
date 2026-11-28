"""Offline GPU measurements and scored trials for AutoPILOT."""
from __future__ import annotations

import ctypes
import json
import os
import shutil
import signal
import subprocess
import tarfile
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from gga.protocol import tools

from agent.phase13b import capacites13b
from agent.phase15a import Architecte15, synthesiser15
from evaluation.phase14_banc import banc14
from outils.phase14_gpu import inkling14


MODEL15 = "overseer66/qwen3-8-27b-nvfp4/PyTorch/default/1"
WHEEL15 = "jsday96/vllm-0-32-0"
JEUX15 = ("asteroid_capitalist", "blarglike", "off_line")


def mesurer_vram15():
    valeurs=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.used,memory.total",
                                      "--format=csv,noheader,nounits"], text=True).splitlines()
    nom, utilise, total = valeurs[0].rsplit(",", 2)
    return {"nom":nom, "utilisee_mio":int(utilise), "totale_mio":int(total)}


def rendre_pilote_visible15(dossier, env):
    """Let the offline compiler link to the installed NVIDIA driver SONAME."""
    try:
        catalogue = subprocess.check_output(["ldconfig", "-p"], text=True, timeout=8)
    except (OSError, subprocess.SubprocessError):
        catalogue = ""
    candidats = [Path(l.rsplit("=>", 1)[1].strip()) for l in catalogue.splitlines()
                  if l.lstrip().startswith("libcuda.so.1 ") and "x86-64" in l and "=>" in l]
    if not any(p.is_file() for p in candidats):
        try:
            charge = ctypes.CDLL("libcuda.so.1")
            lignes = Path("/proc/self/maps").read_text().splitlines()
            candidats.extend(Path(l.split(maxsplit=5)[-1]) for l in lignes
                             if "/libcuda.so." in l and "stubs" not in l)
            del charge
        except OSError:
            pass
        chemins = (*filter(None,env.get("LD_LIBRARY_PATH","").split(os.pathsep)),
                   "/usr/lib/x86_64-linux-gnu","/usr/local/nvidia/lib64","/usr/local/nvidia/lib")
        candidats.extend(Path(repertoire)/"libcuda.so.1" for repertoire in chemins)
    pilote = next((p for p in candidats if p.is_file()), None)
    if pilote is None:
        return None
    (dossier/"libcuda.so").symlink_to(pilote.resolve())
    env["LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(dossier), env.get("LIBRARY_PATH"))))
    return pilote.resolve()


def runtime15(dossier, racine, sortie):
    portable = next(racine.rglob("cpython-3.12.*-x86_64-linux-gnu-install_only.tgz.bin"))
    import hashlib
    with portable.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != (portable.parent/"SHA256SUM.txt").read_text().split()[0]:
            raise ValueError("Python portable divergent")
    with tarfile.open(portable, "r:gz") as archive:
        archive.extractall(dossier, filter="data")
    roue = next(racine.glob("datasets/**/uv-*.whl"), None)
    if roue is None:
        roue = next(racine.rglob("uv-*.whl"))
    uv, venv = dossier/"uv", dossier/"venv"
    with zipfile.ZipFile(roue) as z:
        nom = next(n for n in z.namelist() if n.endswith("/uv"))
        uv.write_bytes(z.read(nom))
    uv.chmod(0o755)
    lien = next(racine.rglob("vllm-0.32.0-*.whl")).parent
    env = {**os.environ, "UV_CACHE_DIR":str(dossier/"uv-cache"),"UV_LINK_MODE":"copy",
           "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","VLLM_NO_USAGE_STATS":"1",
           "DO_NOT_TRACK":"1","TOKENIZERS_PARALLELISM":"false","VLLM_USE_FLASHINFER_SAMPLER":"0"}
    chemin_pilote = rendre_pilote_visible15(dossier, env)
    python=venv/"bin/python"
    with (sortie/"phase15a-uv.log").open("w", encoding="utf8") as f:
        f.write(f"Pilote CUDA pour l’édition de liens : {chemin_pilote}\n")
        f.flush()
        subprocess.run([uv,"venv","--python",dossier/"python/bin/python3.12",venv],
                       env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=90)
        subprocess.run([uv,"pip","install","--python",python,"--no-index","--find-links",lien,"vllm==0.32.0"],
                       env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=300)
    shutil.rmtree(dossier/"uv-cache",ignore_errors=True)
    return venv,env


@contextmanager
def servir15(venv, env, racine, sortie, *, parallele=False, configurations=None, cache_prefixe=True):
    poids = next(racine.rglob("Qwen3.8-27B-NVFP4/model.safetensors"))
    if poids.stat().st_size != 22568192096:
        raise ValueError(f"Taille du checkpoint divergente: {poids.stat().st_size}")
    config = json.loads((poids.parent/"config.json").read_bytes())
    quant = config.get("quantization_config")
    print("Modèle NVFP4 local trouvé", poids.parent.name, flush=True)
    base = [venv/"bin/vllm","serve",str(poids.parent),"--host","127.0.0.1","--port","19010",
            "--served-model-name","phase11-qwen","--gpu-memory-utilization",".52","--max-model-len","4096",
            "--max-num-seqs","1","--cpu-offload-gb","0","--limit-mm-per-prompt",'{"image":4,"video":0}',
            "--linear-backend","cutlass","--attention-backend","TRITON_ATTN","--gdn-prefill-backend","triton",
            "--kernel-config",'{"enable_flashinfer_autotune":false}',"--enable-prefix-caching",
            "--compilation-config",'{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2]}']
    if cache_prefixe is None:
        base.remove("--enable-prefix-caching")
    elif not cache_prefixe:
        # The engine caches prefixes by default: removing the flag is not enough.
        base[base.index("--enable-prefix-caching")]="--no-enable-prefix-caching"
    if parallele:
        base[base.index("--gpu-memory-utilization")+1]=".50"
        base+=["--kv-cache-memory-bytes",str(3*2**30),"--skip-mm-profiling"]
    opener = build_opener(ProxyHandler({}))
    erreurs=[]
    variantes = configurations or (("mtp", 1, None), ("sans-mtp", 0, None))
    for mode, profondeur, graphes, *options in variantes:
        spec,limite=options[0] if options else ({},175 if profondeur>1 else 265)
        args = list(base)
        if graphes is not None:
            index = args.index("--compilation-config") + 1
            config_graphes = json.loads(args[index])
            config_graphes["cudagraph_capture_sizes"] = graphes
            args[index] = json.dumps(config_graphes, separators=(",", ":"))
        if profondeur:
            args += ["--speculative-config", json.dumps({"method":"mtp","num_speculative_tokens":profondeur,**spec})]
        debut=time.monotonic()
        with (sortie/f"phase15a-vllm-{mode}.log").open("w",encoding="utf8") as f:
            p=subprocess.Popen(args,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                while time.monotonic()-debut < limite:
                    if p.poll() is not None:
                        erreurs.append({"mode":mode,"code":p.returncode})
                        break
                    try:
                        with opener.open("http://127.0.0.1:19010/health",timeout=.7) as reponse:
                            if reponse.status==200:
                                break
                    except OSError:
                        time.sleep(.5)
                else:
                    erreurs.append({"mode":mode,"timeout":True})
                if erreurs and erreurs[-1]["mode"] == mode:
                    continue
                infos={"mode":mode,"sante_s":time.monotonic()-debut,"vram":mesurer_vram15(),
                       "backend_lineaire":"cutlass","cpu_offload_gb":0,
                       "erreurs_tentatives":erreurs,"quantification_config":quant}
                if configurations:
                    infos.update(mtp_tokens=profondeur if mode.startswith("mtp") else None,
                                 speculative_tokens=profondeur,cuda_graphes=graphes,http_health=200)
                infos["pic_vram_mio"]=infos["vram"]["utilisee_mio"]
                arret=threading.Event()
                def suivre():
                    while not arret.wait(2.):
                        try:
                            infos["pic_vram_mio"]=max(infos["pic_vram_mio"],mesurer_vram15()["utilisee_mio"])
                        except (OSError, subprocess.SubprocessError):
                            return
                surveillance=threading.Thread(target=suivre,daemon=True)
                surveillance.start()
                try:
                    yield infos
                finally:
                    arret.set()
                    surveillance.join(timeout=3)
                return
            finally:
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:
                        p.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        os.killpg(p.pid,signal.SIGKILL)
                        p.wait(timeout=6)
    raise RuntimeError(f"vLLM indisponible hors ligne: {erreurs}")


def replays15(racine, sortie):
    r={}
    expert=Architecte15()
    racines={"asteroid_capitalist":"phase14-pilote-13c-asteroid_capitalist-18997-replay",
             "blarglike":"phase14-trace-13c-blarglike-18997-replay"}
    for jeu,dossier in racines.items():
        p=next(racine.rglob(dossier))
        lignes=json.loads((p/"index.json").read_bytes())
        assert len(lignes)==10
        fmt = lignes[0]
        w,h = fmt["width"], fmt["height"]
        cap,ops=capacites13b(fmt["controls"] or "",fmt["description"] or "",tools(w,h))
        images=[(p/Path(x["image"]).name).read_bytes() for x in lignes]
        fit=(2,5,8)
        reserve=tuple(im for i,im in enumerate(images) if i not in fit)
        programme,clusters,g,preuves,ms=synthesiser15(expert,tuple(images[i] for i in fit),reserve,
                                                       cap,ops,(w,h),f"{fmt['description']}\n{fmt['controls']}")
        r[jeu]={"programme":asdict(programme) if programme else None,"clusters":[asdict(c) for c in clusters],
                "geometrie":asdict(g) if g else None,"validations":preuves,"temps_total_ms":ms,
                "separation_fit_s":[lignes[i]["t_s"] for i in fit]}
        print(json.dumps({"jeu":jeu,"valide":programme is not None,"essais":len(preuves)},ensure_ascii=False),flush=True)
        (sortie/"phase15a-replay.json").write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf8")
    return r


def detacher15(revision, hashes, codes, pins, sortie, *, relecture_seule=False, origine=None):
    origine=time.monotonic() if origine is None else origine
    racine=Path("/kaggle/input")
    sortie=Path(sortie)
    etat={"revision":revision,"hashes":hashes,"mode":"replay" if relecture_seule else "dual"}
    fichier=sortie/"phase15a-rapport-final.json"

    def log():
        fichier.write_text(json.dumps(etat,ensure_ascii=False,indent=2),encoding="utf8")

    log()
    try:
        if relecture_seule:
            with inkling14(pins,sortie,raisonner=384) as (_, ink):
                etat["architecte"]=ink
                log()
                etat["replay"]=replays15(racine,sortie)
            return etat
        with tempfile.TemporaryDirectory(prefix="phase15a-vllm-") as temp, ThreadPoolExecutor(max_workers=1) as pool:
            inst = pool.submit(runtime15,Path(temp),racine,sortie)
            with inkling14(pins,sortie,raisonner=384) as (_, ink):
                etat["architecte"]=ink
                etat["architecte_pret_s"]=time.monotonic()-origine
                log()
                venv,env = inst.result()
                etat["installation_prete_s"]=time.monotonic()-origine
                with servir15(venv,env,racine,sortie) as acteur:
                    etat["acteur"]=acteur
                    etat["boot_dual_s"]=time.monotonic()-origine
                    print(json.dumps({k:etat[k] for k in ("acteur","boot_dual_s")}),flush=True)
                    log()
                    traces=tuple((b,j,18997) for b in codes for j in JEUX15 if j!="off_line")
                    etat["live"]=banc14(codes,sortie,jeux=JEUX15,bras=("14b","15a"),
                                        prefixe="phase15a-live",traces=traces,
                                        instrumentation=INSTRUMENTATION15)
    except Exception as e:
        etat["erreur"]=f"{type(e).__name__}: {e}"
        print(etat["erreur"],flush=True)
    finally:
        log()
    return etat


INSTRUMENTATION15='''
class Agent(Agent):
    def step(self, obs, tools):
        a=super().step(obs,tools)
        stats=a.meta.get("banc_phase13")
        if stats is not None and hasattr(self,"resultats15"):
            stats["architecte15"]=self.resultats15
            stats["autopilot_cpu_ms"]=self.latences15[-180:]
            stats["reveils15"]=self.raison15
        if a.meta.get("phase","").startswith("autopilot15") and a.tool!="skip":
            meta=dict(a.meta)
            meta["phase14_trace"]={"plan":str(a.params),"see":"AutoPILOT","acteur_ms":None}
            return Action(a.tool,a.params,meta)
        return a
'''
