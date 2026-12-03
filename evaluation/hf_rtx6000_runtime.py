"""Provision the pinned A20 wheelhouse and checkpoint inside a disposable HF Job."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from huggingface_hub import HfApi, snapshot_download

WORK = Path("/work/a20")
MODEL = WORK/"model"
WHEELS = WORK/"wheels"
ENGINE = WORK/"engine"


def record(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    tmp.replace(path)


def publisher(repo, ident, out):
    if not os.environ.get("HF_TOKEN"):
        raise ValueError("HF_TOKEN is required to persist the private evidence")
    api = HfApi()
    if api.repo_info(repo,repo_type="dataset").private is not True:
        raise ValueError("Evidence destination must be a private dataset")
    secret = os.environ["HF_TOKEN"].encode()

    def publish():
        for path in out.iterdir():
            if path.is_file() and secret in path.read_bytes():
                raise ValueError("Secret detected in evidence")
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=out,
                          path_in_repo=f"runs/{ident}", ignore_patterns=["*.tmp"],
                          commit_message=f"Persist {ident} evidence")
    return publish


def download_model(manifest):
    repo, rev = manifest["model"], manifest["model_sha"]
    info = HfApi().model_info(repo,revision=rev,files_metadata=True,token=False)
    files = [s.rfilename for s in info.siblings if (
        "/" not in s.rfilename and not s.rfilename.startswith(".")
        or s.rfilename.startswith("runtime/mtp-int4-g32/") and not s.rfilename.endswith(".gitattributes"))]
    snapshot_download(repo,revision=rev,local_dir=MODEL,allow_patterns=files,token=False,max_workers=12)
    return sum(s.size or 0 for s in info.siblings if s.rfilename in files)


def install_engine(manifest, env, log):
    snapshot_download(manifest["wheelhouse"],repo_type="dataset",revision=manifest["wheelhouse_sha"],
                      local_dir=WHEELS,allow_patterns=["requirements.lock","wheels/*.whl","hot_tokens_64k.pt"],
                      token=False,max_workers=12)
    uv = WORK/"uv"
    (whl,) = (WHEELS/"wheels").glob("uv-*.whl")
    with zipfile.ZipFile(whl) as archive:
        (name,) = (n for n in archive.namelist() if n.endswith("/uv"))
        data = archive.read(name)
    if not data.startswith(b"\x7fELF"):
        raise ValueError("Expected the pinned Linux uv binary")
    uv.write_bytes(data)
    uv.chmod(0o755)
    (sglang,) = (WHEELS/"wheels").glob("sglang-*.whl")
    with log.open("wb") as file:
        subprocess.run([uv,"venv","--python","python3.12",ENGINE],env=env,check=True,
                       stdout=file,stderr=subprocess.STDOUT,timeout=60)
        subprocess.run([uv,"pip","install","--python",ENGINE/"bin/python","--no-index",
                        "--find-links",WHEELS/"wheels","-r",WHEELS/"requirements.lock",sglang],
                       env=env,check=True,stdout=file,stderr=subprocess.STDOUT,timeout=360)
    return sglang.name


def patch_drafter_config(drafter_dir: Path, model_dir: Path | None = None) -> None:
    cfg_path = drafter_dir/"config.json"
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    conf = data.get("quantization_config") or {}
    if conf.get("quant_method") != "compressed-tensors" or "mtp_routed_experts" not in conf.get("config_groups", {}):
        raise ValueError("Unexpected MTP drafter quantization config")
    groupe = conf["config_groups"]["mtp_routed_experts"]
    poids = groupe["weights"]
    if (poids.get("num_bits"), poids.get("group_size"), poids.get("symmetric")) != (4, 32, True):
        raise ValueError("Expected INT4 symmetric group32 MTP drafter")
    groupe["targets"] = [r"re:^mtp\.layers\.0\.mlp\.experts\.[0-9]+\.(gate_proj|up_proj|down_proj)$"]
    conf["ignore"] = [r"re:^(?!mtp\.layers\.0\.mlp\.experts(?:\.|$)).*"]
    cfg_path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    if model_dir is not None:
        for nom in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                    "preprocessor_config.json", "generation_config.json"):
            if (model_dir/nom).is_file() and not (drafter_dir/nom).exists():
                try:
                    (drafter_dir/nom).symlink_to(model_dir/nom)
                except OSError:
                    shutil.copy2(model_dir/nom, drafter_dir/nom)


def prime_shards():
    index = json.loads((MODEL/"model.safetensors.index.json").read_bytes())
    shards = sorted({MODEL/n for n in index["weight_map"].values()}
                    | set((MODEL/"runtime/mtp-int4-g32").glob("*.safetensors")))
    if len(shards)!=27 or sum("model-plefp8-" in f.name for f in shards)!=10:
        raise ValueError("Unexpected A20 shard layout")
    def lire(p):
        with p.open("rb",buffering=0) as f:
            tampon = bytearray(16<<20)
            while f.readinto(tampon):
                pass
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lire,shards))
    return shards


def cuda_env(env):
    (cuda,) = ENGINE.glob("lib/python*/site-packages/nvidia/cu13")
    libs = cuda/"lib"
    if not (cuda/"lib64").exists():
        (cuda/"lib64").symlink_to("lib")
    for p in sorted(libs.glob("*.so.*")):
        lien = libs/re.sub(r"\.so\..*$",".so",p.name)
        if not lien.exists() and not lien.is_symlink():
            lien.symlink_to(p.name)
    pilotes = [p for d in ("/usr/local/nvidia/lib64","/usr/local/nvidia/lib",
                           "/usr/lib/x86_64-linux-gnu","/usr/lib64")
               for p in Path(d).glob("libcuda.so*") if p.is_file()]
    if not pilotes:
        raise RuntimeError("CUDA driver not exposed")
    pilote = pilotes[0].resolve()
    for nom in ("libcuda.so", "libcuda.so.1"):
        if not (libs/nom).exists():
            (libs/nom).symlink_to(pilote)
    lib_dirs = f"{cuda/'lib64'}:{libs}:{pilote.parent}"
    gpp = next((p for c in ("g++-15","g++-14","g++-13","g++-12","g++") if (p:=shutil.which(c))),None)
    if gpp is None or not (cuda/"bin/nvcc").exists():
        raise RuntimeError("CUDA or C++ compiler missing")
    cache = WORK/"cache"
    cache.mkdir()
    env.update(CUDA_HOME=str(cuda),CUDACXX=str(cuda/"bin/nvcc"),
               PATH=f"{cuda/'bin'}:{ENGINE/'bin'}:"+env.get("PATH",""),
               LD_LIBRARY_PATH=f"{lib_dirs}:"+env.get("LD_LIBRARY_PATH",""),
               LIBRARY_PATH=f"{lib_dirs}:"+env.get("LIBRARY_PATH",""),
               CC=gpp.replace("g++","gcc"),CXX=gpp,CUDAHOSTCXX=gpp,TORCH_CUDA_ARCH_LIST="12.0",
               XDG_CACHE_HOME=str(cache),SGLANG_CACHE_DIR=str(cache/"sglang"),
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               OMP_NUM_THREADS="8",MAX_JOBS="8",TOKENIZERS_PARALLELISM="false",
               SGLANG_ENABLE_SM120_LOWM_BF16_GEMM="1",SGLANG_SM120_ONLINE_MXFP8="0",
               SGLANG_SM120_LOWM_FP8_WEIGHT="0",SGLANG_SM120_LM_HEAD_FP8="0",
               SGLANG_MAMBA_CONV_DTYPE="bfloat16",SGLANG_NUMA_BIND_V2="false",
               SGLANG_MM_PREPROCESS_DEVICE="cpu",NUMPY_MADVISE_HUGEPAGE="0",
               HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")


def gpu():
    rep = subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,memory.total,memory.used",
                                   "--format=csv,noheader,nounits"],text=True,timeout=8).strip().splitlines()
    if len(rep)!=1:
        raise RuntimeError("A20 expects one dedicated GPU")
    nom,driver,total,used = map(str.strip,rep[0].split(","))
    return {"model":nom,"driver":driver,"total_mib":int(total),"used_mib":int(used)}


def collect_vram(out, proc):
    with (out/"gpu.jsonl").open("a",encoding="utf-8",buffering=1) as file:
        while proc.poll() is None:
            try:
                file.write(json.dumps(gpu())+"\n")
            except (subprocess.SubprocessError,ValueError):
                pass
            time.sleep(4.)


def serve(manifest, out):
    start = time.monotonic()
    env = {k:v for k,v in os.environ.items() if k != "HF_TOKEN"}
    env.update(UV_CACHE_DIR=str(WORK/"uv-cache"), UV_LINK_MODE="copy")
    device = gpu()
    if "RTX PRO 6000" not in device["model"] or device["total_mib"]<90000:
        raise RuntimeError("Expected the 96 GB RTX PRO 6000")
    record(out/"boot.json",{"phase":"provisioning","gpu":device,"model_revision":manifest["model_sha"],
                            "wheelhouse_revision":manifest["wheelhouse_sha"]})
    print("Downloading pinned A20 weights and wheelhouse",flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        model = pool.submit(download_model,manifest)
        engine = pool.submit(install_engine,manifest,env,out/"install.log")
        octets = model.result()
        wheel = engine.result()
    download_s = time.monotonic()-start
    print(f"A20 provisioned in {download_s:.1f} s, {octets} model bytes, {wheel}",flush=True)
    fingerprints = {
        MODEL/"config.json":"2925a0d0989384e0ef7973a14c97ba9c8dfc82c4ca3684d2e83cf4f57db6c172",
        MODEL/"chat_template.jinja":"c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
        MODEL/"tokenizer.json":"06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
    }
    for file,wanted in fingerprints.items():
        if hashlib.sha256(file.read_bytes()).hexdigest()!=wanted:
            raise ValueError("Unexpected A20 artifact: "+file.name)
    if not (WHEELS/"hot_tokens_64k.pt").is_file():
        raise ValueError("Missing A20 FR-Spec token map")
    patch_drafter_config(MODEL/"runtime/mtp-int4-g32", MODEL)
    cuda_env(env)
    demarrage = time.monotonic()
    shards = prime_shards()
    prelecture_s = time.monotonic()-demarrage
    args = manifest["arguments"]
    with (out/"sglang.log").open("wb") as log:
        proc = subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    threading.Thread(target=collect_vram,args=(out,proc),daemon=True).start()
    try:
        opener = build_opener(ProxyHandler({}))
        while time.monotonic()-demarrage<900:
            if proc.poll() is not None:
                raise RuntimeError(f"SGLang exited ({proc.returncode})")
            try:
                with opener.open("http://127.0.0.1:19010/health",timeout=2) as reponse:
                    if reponse.status==200:
                        break
            except (OSError,URLError):
                pass
            time.sleep(1.)
        else:
            raise TimeoutError("A20 health timed out")
        for p in shards:
            if "model-plefp8-" not in p.name:
                with p.open("rb") as file:
                    os.posix_fadvise(file.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    except BaseException:
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait(timeout=10)
        raise
    record(out/"boot.json",{"phase":"ready","gpu_after_health":gpu(),"health":200,
                            "business_boot_s":time.monotonic()-demarrage,"prelecture_s":prelecture_s,
                            "provisioning_s":download_s,"total_ready_s":time.monotonic()-start,
                            "wheel":wheel,"argv":args,"model_revision":manifest["model_sha"],
                            "wheelhouse_revision":manifest["wheelhouse_sha"]})
    return proc
