"""Lance SGLang depuis les distributions et les poids montés hors ligne."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path
from urllib.request import urlopen


class SGLangLocal10:
    PORT = 19010

    def __init__(self, montages=Path("/kaggle/input"), *, delai=225):
        self.montages, self.delai = montages, delai
        self.dossier = Path(tempfile.mkdtemp(prefix="gga10-sgl-"))
        self.log = Path("/kaggle/working/phase10-sglang.log")
        self.processus = None

    def _fichier(self, motif, contexte):
        fichiers = sorted(p for p in self.montages.rglob(motif) if contexte in p.parts)
        if len(fichiers) != 1:
            raise FileNotFoundError(f"{motif} dans {contexte}: {len(fichiers)}")
        return fichiers[0]

    def _paquets(self, env, echeance):
        portable = self._fichier("cpython-3.12.*-x86_64-linux-gnu-install_only.tgz.bin", "py312-portable")
        with portable.open("rb") as f:
            somme = hashlib.file_digest(f, "sha256").hexdigest()
        if somme != (portable.parent/"SHA256SUM.txt").read_text().split()[0]:
            raise ValueError("Empreinte de Python portable invalide.")
        with tarfile.open(portable,"r:gz") as f:
            f.extractall(self.dossier, filter="data")
        lock = self._fichier("requirements.lock", "pennyroyal-v253")
        roues = lock.parent/"wheels"
        (wheel_uv,) = roues.glob("uv-*.whl")
        with zipfile.ZipFile(wheel_uv) as w:
            (nom,) = (n for n in w.namelist() if n.endswith("/uv"))
            b = w.read(nom)
        if not b.startswith(b"\x7fELF"):
            raise ValueError("Le lanceur uv n'est pas un binaire Linux.")
        uv, venv = self.dossier/"uv", self.dossier/"venv"
        uv.write_bytes(b)
        uv.chmod(0o755)
        def executer(cmd):
            budget = echeance - time.perf_counter()
            if budget <= 0:
                raise TimeoutError("L'installation hors ligne de SGLang dépasse son budget.")
            try:
                subprocess.run(cmd, check=True, env=env, timeout=budget)
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError("L'installation hors ligne de SGLang dépasse son budget.") from exc

        executer([uv,"venv","--python",self.dossier/"python/bin/python3.12",venv])
        pip = [uv,"pip","install","--python",venv/"bin/python","--no-index","--find-links",roues]
        (sgl,) = roues.glob("sglang-*.whl")
        executer([*pip, "-r", lock, sgl])
        return venv

    def _cuda(self, venv, env):
        (cuda,) = venv.glob("lib/python*/site-packages/nvidia/cu13")
        libs = cuda/"lib"
        if not (cuda/"lib64").exists():
            (cuda/"lib64").symlink_to("lib")
        for p in sorted(libs.glob("*.so.*")):
            lien=libs/re.sub(r"\.so\..*$",".so",p.name)
            if not lien.exists() and not lien.is_symlink():
                lien.symlink_to(p.name)
        if not (libs/"libcuda.so").exists():
            pilotes = [p for rep in ("/usr/local/nvidia/lib64","/usr/local/nvidia/lib","/usr/lib/x86_64-linux-gnu","/usr/lib64")
                        for p in Path(rep).glob("libcuda.so*") if p.is_file()]
            if not pilotes:
                raise RuntimeError("Pilote CUDA non trouvé.")
            (libs/"libcuda.so").symlink_to(pilotes[0].resolve())
        gpp = next((shutil.which(c) for c in ("g++-15","g++-14","g++-13","g++-12","g++") if shutil.which(c)), None)
        if gpp is None or not (cuda/"bin/nvcc").exists():
            raise RuntimeError("Compilateurs CUDA et C++ indisponibles.")
        cache=self.dossier/"cache"
        cache.mkdir()
        env.update(CUDA_HOME=str(cuda),CUDACXX=str(cuda/"bin/nvcc"),
                   PATH=f"{cuda/'bin'}:{venv/'bin'}:"+env.get("PATH",""),
                   LD_LIBRARY_PATH=f"{cuda/'lib64'}:{libs}:"+env.get("LD_LIBRARY_PATH",""),
                   CC=gpp.replace("g++","gcc"),CXX=gpp,CUDAHOSTCXX=gpp,TORCH_CUDA_ARCH_LIST="12.0",
                   XDG_CACHE_HOME=str(cache),SGLANG_CACHE_DIR=str(cache/"sglang"),
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                   OMP_NUM_THREADS="8",MAX_JOBS="8",TOKENIZERS_PARALLELISM="false",
                   SGLANG_ENABLE_SM120_LOWM_BF16_GEMM="1",SGLANG_SM120_ONLINE_MXFP8="0",
                   SGLANG_SM120_LOWM_FP8_WEIGHT="0",SGLANG_SM120_LM_HEAD_FP8="0",
                   SGLANG_MAMBA_CONV_DTYPE="bfloat16",SGLANG_NUMA_BIND_V2="false",
                   SGLANG_MM_PREPROCESS_DEVICE="cpu",NUMPY_MADVISE_HUGEPAGE="0")

    def _modeles(self, mtp=True, *, cible_slug="intel-qwen3.8-flash-next-w4a16-autoround"):
        cible=self._fichier("model.safetensors.index.json",cible_slug).parent
        q=json.loads((cible/"config.json").read_text())["quantization_config"]
        if q.get("quant_method") != "auto-round" or q.get("bits") != 4:
            raise ValueError("Qwen doit être en AutoRound quatre bits.")
        if not mtp:
            return cible, None
        candidats=[]
        for p in self.montages.rglob("config.json"):
            if "albucino-qwen3-8-flash-next-drafter" not in p.parts:
                continue
            data=json.loads(p.read_text())
            conf=data.get("quantization_config",{})
            if conf.get("quant_method")=="compressed-tensors" and "mtp_routed_experts" in conf.get("config_groups",{}):
                candidats.append((p.parent,data))
        (rep,d),=candidats
        conf=d["quantization_config"]
        groupe=conf["config_groups"]["mtp_routed_experts"]
        poids=groupe["weights"]
        if (poids["num_bits"],poids["group_size"],poids["symmetric"])!=(4,32,True):
            raise ValueError("Le brouillon doit être INT4 symétrique group32.")
        groupe["targets"]=[r"re:^mtp\.layers\.0\.mlp\.experts\.[0-9]+\.(gate_proj|up_proj|down_proj)$"]
        conf["ignore"]=[r"re:^(?!mtp\.layers\.0\.mlp\.experts(?:\.|$)).*"]
        brouillon=self.dossier/"draft"
        brouillon.mkdir()
        index=rep/"model.safetensors.index.json"
        fichiers=set(json.loads(index.read_text())["weight_map"].values())
        if any(Path(n).name!=n or not (rep/n).is_file() for n in fichiers):
            raise ValueError("Index des poids du brouillon incohérent.")
        for n in sorted(fichiers|{index.name}):
            (brouillon/n).symlink_to(rep/n)
        for n in ("tokenizer.json","tokenizer_config.json","chat_template.jinja","preprocessor_config.json","generation_config.json"):
            if (cible/n).is_file():
                (brouillon/n).symlink_to(cible/n)
        (brouillon/"config.json").write_text(json.dumps(d))
        return cible,brouillon

    def demarrer(self):
        debut=time.perf_counter()
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1",self.PORT)) == 0:
                raise RuntimeError("Le port local de SGLang est occupé.")
        env={k:v for k,v in os.environ.items() if k!="PYTHONPATH"}
        env.update(UV_OFFLINE="1",UV_PYTHON_DOWNLOADS="never",PYTHONNOUSERSITE="1",HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1",HF_DATASETS_OFFLINE="1",NO_PROXY="127.0.0.1,localhost")
        venv=self._paquets(env, debut + self.delai)
        self._cuda(venv,env)
        cible,brouillon=self._modeles()
        cmd=[str(venv/"bin/sglang"),"serve","--model-path",str(cible),"--load-format","safetensors",
             "--served-model-name","phase10-qwen","--host","127.0.0.1","--port",str(self.PORT),
             "--tensor-parallel-size","1","--dtype","bfloat16","--quantization","auto-round",
             "--kv-cache-dtype","fp8_e4m3","--mem-fraction-static","0.86","--context-length","8192","--page-size","64",
             "--max-running-requests","1","--chunked-prefill-size","8192","--max-prefill-tokens","8192",
             "--cuda-graph-max-bs-decode","1","--cuda-graph-bs-decode","1",
             "--mamba-ssm-dtype","bfloat16","--max-mamba-cache-size","16","--mamba-radix-cache-strategy","extra_buffer",
             "--mamba-track-interval","64","--mamba-backend","flashinfer","--linear-attn-decode-backend","flashinfer",
             "--linear-attn-prefill-backend","flashinfer","--ple-offload-embedding","--trust-remote-code",
             "--model-loader-extra-config",'{"enable_multithread_load":false}',
             "--mm-feature-transport","cpu","--image-processor-backend","pil",
             "--reasoning-parser","qwen3","--tool-call-parser","qwen3_coder",
             "--disable-flashinfer-autotune","--weight-loader-prefetch-checkpoints","--weight-loader-drop-cache-after-load",
             "--gdn-mtp-cache-mode","none","--speculative-algorithm","NEXTN","--speculative-num-steps","3",
             "--speculative-eagle-topk","1","--speculative-num-draft-tokens","4",
             "--speculative-draft-model-path",str(brouillon),"--speculative-draft-model-quantization","compressed-tensors",
             "--speculative-draft-kv-cache-dtype","fp8_e4m3"]
        if (cible/"chat_template.jinja").is_file():
            cmd += ["--chat-template",str(cible/"chat_template.jinja")]
        with self.log.open("wb") as journal:
            self.processus=subprocess.Popen(cmd,env=env,stdout=journal,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while time.perf_counter()-debut < self.delai:
                if self.processus.poll() is not None:
                    raise RuntimeError(f"SGLang quitté: {self.processus.returncode}.")
                try:
                    with urlopen(f"http://127.0.0.1:{self.PORT}/health",timeout=2.) as r:
                        if r.status==200:
                            self.demarrage_s=time.perf_counter()-debut
                            print(f"SGLang prêt en {self.demarrage_s:.2f} s",flush=True)
                            return self
                except OSError:
                    pass
                time.sleep(.5)
            raise TimeoutError("Le démarrage SGLang dépasse le budget d'audit.")
        except (TimeoutError,RuntimeError):
            self.arreter()
            if self.log.exists():
                print(self.log.read_text(errors="replace")[-9000:],flush=True)
            raise

    def arreter(self):
        if self.processus is not None and self.processus.poll() is None:
            self.processus.terminate()
            try:
                self.processus.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.processus.kill()
                self.processus.wait(timeout=5)
