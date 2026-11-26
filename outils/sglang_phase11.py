"""Démarrage instrumenté du serveur SGLang hors ligne."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import tarfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import build_opener, ProxyHandler

from outils.sglang_phase10 import SGLangLocal10


DELAI_PHASE11 = 780


class SGLangLocal11(SGLangLocal10):
    def __init__(self, *, delai=DELAI_PHASE11, mtp=True, roues_locales=True, poids_locaux=True, fp8ple=False,
                 diagnostic_immediat=False):
        super().__init__(delai=delai)
        self.log = self.log.with_name("phase11-sglang.log")
        self.origine = time.monotonic()
        self.mtp = mtp
        self.roues_locales = roues_locales
        self.poids_locaux = poids_locaux
        self.fp8ple = fp8ple
        self.diagnostic_immediat = diagnostic_immediat
        self.roues_pretes = threading.Event()
        self.arret_prefetch = threading.Event()
        self.opener = build_opener(ProxyHandler({}))
        self.verrous_log = threading.Lock()

    def _trace(self, phase, message):
        ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        ligne = f"{ts} +{time.monotonic()-self.origine:.3f}s {phase} {message}"
        with self.verrous_log:
            print(ligne, flush=True)
            with self.log.open("a", encoding="utf-8") as f:
                f.write(ligne + "\n")

    def _lire(self, proc, phase):
        for ligne in proc.stdout:
            self._trace(phase, ligne.rstrip())

    def _commande(self, cmd, phase, env, echeance):
        budget = echeance - time.monotonic()
        if budget <= 0:
            raise TimeoutError(phase)
        self._trace(phase, "début")
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", start_new_session=True)
        lecture = threading.Thread(target=self._lire, args=(proc, phase), daemon=True)
        lecture.start()
        try:
            if proc.wait(timeout=budget):
                raise RuntimeError(f"{phase}: retour {proc.returncode}")
        except subprocess.TimeoutExpired as e:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise TimeoutError(phase) from e
        finally:
            lecture.join(timeout=2)
        self._trace(phase, "terminé")

    def _paquets(self, env, echeance):
        self._trace("python", "vérification et extraction")
        portable = self._fichier("cpython-3.12.*-x86_64-linux-gnu-install_only.tgz.bin", "py312-portable")
        with portable.open("rb") as f:
            empreinte = hashlib.file_digest(f, "sha256").hexdigest()
        if empreinte != (portable.parent/"SHA256SUM.txt").read_text().split()[0]:
            raise ValueError("Empreinte incorrecte du Python portable.")
        with tarfile.open(portable, "r:gz") as archive:
            archive.extractall(self.dossier, filter="data")
        self._trace("python", "extrait")
        lock = self._fichier("requirements.lock", "pennyroyal-v253")
        distant = lock.parent/"wheels"
        roues = distant
        if self.roues_locales:
            fichiers = sorted(distant.glob("*.whl"), key=lambda p: p.stat().st_size, reverse=True)
            poids = sum(p.stat().st_size for p in fichiers)
            libre = shutil.disk_usage(self.dossier).free
            self._trace("roues", f"{len(fichiers)} roues, {poids/2**30:.2f} Gio, {libre/2**30:.2f} Gio libres")
            if libre > 3*poids + 2**30:
                roues = self.dossier/"wheels"
                roues.mkdir()
                pool = ThreadPoolExecutor(max_workers=12)
                def copier(p):
                    shutil.copyfile(p, roues/p.name)
                    if p.stat().st_size >= 128*2**20:
                        self._trace("roues", p.name)
                jobs = [pool.submit(copier, p) for p in fichiers]
                finis, attente = wait(jobs, timeout=max(0, echeance-time.monotonic()))
                pool.shutdown(wait=False, cancel_futures=True)
                if attente:
                    raise TimeoutError("Copie du wheelhouse")
                for job in finis:
                    job.result()
            else:
                self._trace("roues", "installation depuis le montage, espace de copie insuffisant")
        (wheel_uv,) = roues.glob("uv-*.whl")
        with zipfile.ZipFile(wheel_uv) as z:
            (nom,) = (n for n in z.namelist() if n.endswith("/uv"))
            uv_bin = z.read(nom)
        if not uv_bin.startswith(b"\x7fELF"):
            raise ValueError("uv doit être un exécutable Linux.")
        uv, venv = self.dossier/"uv", self.dossier/"venv"
        uv.write_bytes(uv_bin)
        uv.chmod(0o755)
        python = self.dossier/"python/bin/python3.12"
        self.roues_pretes.set()
        self._commande([uv,"venv","--python",python,venv], "uv-venv", env, echeance)
        (sgl,) = roues.glob("sglang-*.whl")
        self._commande([uv,"pip","install","--python",venv/"bin/python","--no-index",
                        "--find-links",roues,"-r",lock,sgl], "uv-install", env, echeance)
        return venv

    def _arguments(self, venv, cible, brouillon):
        args = [str(venv/"bin/sglang"),"serve","--model-path",str(cible),"--load-format","safetensors",
                "--served-model-name","phase11-qwen","--host","127.0.0.1","--port",str(self.PORT),
                "--tensor-parallel-size","1","--dtype","bfloat16","--quantization","auto-round",
                "--kv-cache-dtype","fp8_e4m3","--mem-fraction-static","0.90","--context-length","8192",
                "--page-size","64","--max-running-requests","1","--chunked-prefill-size","8192",
                "--max-prefill-tokens","8192","--cuda-graph-max-bs-decode","1","--cuda-graph-bs-decode","1",
                "--mamba-ssm-dtype","bfloat16","--max-mamba-cache-size","24","--mamba-radix-cache-strategy","extra_buffer",
                "--mamba-track-interval","64","--mamba-backend","flashinfer","--linear-attn-decode-backend","flashinfer",
                "--linear-attn-prefill-backend","flashinfer","--ple-offload-embedding","--trust-remote-code",
                "--model-loader-extra-config",'{"enable_multithread_load":false}',"--mm-feature-transport","cpu",
                "--image-processor-backend","pil","--reasoning-parser","qwen3","--tool-call-parser","qwen3_coder",
                "--disable-flashinfer-autotune","--weight-loader-drop-cache-after-load",
                "--schedule-policy","lpm","--enable-cache-report","--enable-metrics"]
        if not self.poids_locaux:
            args.extend(["--weight-loader-prefetch-checkpoints","--weight-loader-prefetch-num-threads","12"])
        if self.diagnostic_immediat:
            args.extend(["--disable-cuda-graph","--skip-server-warmup"])
        if brouillon is not None:
            args += ["--gdn-mtp-cache-mode","none","--speculative-algorithm","NEXTN","--speculative-num-steps","3",
                     "--speculative-eagle-topk","1","--speculative-num-draft-tokens","4",
                     "--speculative-draft-model-path",str(brouillon),"--speculative-draft-model-quantization","compressed-tensors",
                     "--speculative-draft-kv-cache-dtype","fp8_e4m3"]
        if (cible/"chat_template.jinja").is_file():
            args += ["--chat-template",str(cible/"chat_template.jinja")]
        return args

    def _copier_poids(self, sources):
        t0=time.monotonic()
        fichiers=[]
        vues=[]
        for cible, etiquette in zip(sources,("principal","drafter")):
            if cible is None:
                vues.append(None)
                continue
            rapport=json.loads((cible/"model.safetensors.index.json").read_text())
            shards=set(rapport["weight_map"].values())
            local=self.dossier/etiquette
            local.mkdir()
            for morceau in cible.iterdir():
                futur=local/morceau.name
                if morceau.name in shards:
                    fichiers.append((morceau,futur,morceau.stat().st_size))
                else:
                    futur.symlink_to(morceau,target_is_directory=morceau.is_dir())
            vues.append(local)
        total=sum(x[2] for x in fichiers)
        if shutil.disk_usage(self.dossier).free<total+12*2**30:
            raise RuntimeError("Espace temporaire insuffisant pour les poids locaux.")
        self._trace("poids", f"copie parallèle de {len(fichiers)} shards ({total/2**30:.1f} Gio)")
        def copier(item):
            origine,dest,taille=item
            with origine.open("rb") as src, dest.open("xb") as dst:
                shutil.copyfileobj(src,dst,length=8*2**20)
            if dest.stat().st_size!=taille:
                raise IOError(f"Transfert incomplet de {origine.name}")
            return taille
        courant=0
        prochain=20*2**30
        with ThreadPoolExecutor(max_workers=12) as pool:
            from concurrent.futures import as_completed
            for futur in as_completed(pool.submit(copier,p) for p in sorted(fichiers,key=lambda z:-z[2])):
                courant+=futur.result()
                if courant>=prochain:
                    prochain+=20*2**30
                    self._trace("poids", f"{courant/2**30:.1f}/{total/2**30:.1f} Gio")
        self._trace("poids", f"copie terminée en {time.monotonic()-t0:.1f} s")
        return tuple(vues)

    def _memoire_hote(self):
        mesures = []
        try:
            for ligne in Path("/proc/meminfo").read_text().splitlines():
                if ligne.startswith("MemAvailable:"):
                    mesures.append(f"RAM hôte disponible {int(ligne.split()[1])/2**20:.1f} Gio")
                    break
        except OSError:
            pass
        for nom in ("memory.current", "memory.peak", "memory.max"):
            try:
                nombre = Path("/sys/fs/cgroup", nom).read_text().strip()
                if nombre.isdecimal():
                    mesures.append(f"{nom} {int(nombre)/2**30:.1f} Gio")
            except OSError:
                pass
        return ", ".join(mesures)

    def _prechauffer(self, sources, fin):
        if (not self.roues_pretes.wait(timeout=max(0, fin-time.monotonic()))
                or self.arret_prefetch.is_set()):
            return
        fichiers = []
        for modele in sources:
            if modele is None:
                continue
            try:
                index = json.loads((modele/"model.safetensors.index.json").read_text(encoding="utf-8"))
                for nom in sorted(set(index["weight_map"].values())):
                    p = modele/nom
                    fichiers.append((p, p.stat().st_size))
            except (OSError, ValueError, KeyError) as e:
                self._trace("poids", f"index de prélecture {modele.name}: {e}")
        bloc = 32*2**20
        travaux = ((p, offset, min(bloc, taille-offset))
                   for p, taille in fichiers for offset in range(0, taille, bloc))
        total = sum(taille for _, taille in fichiers)
        lus = 0
        erreurs = set()
        verrou = threading.Lock()
        debut = time.monotonic()
        self._trace("poids", f"prélecture de {len(fichiers)} shards, {total/2**30:.2f} Gio "
                    f"avec 8 lecteurs de 32 Mio. {self._memoire_hote()}")

        def lire():
            nonlocal lus
            tampon = memoryview(bytearray(bloc))
            while not self.arret_prefetch.is_set() and time.monotonic() < fin:
                with verrou:
                    morceau = next(travaux, None)
                if morceau is None:
                    return
                p, offset, restant = morceau
                nombre = 0
                try:
                    with p.open("rb", buffering=0) as f:
                        f.seek(offset)
                        while nombre < restant and not self.arret_prefetch.is_set() and time.monotonic() < fin:
                            n = f.readinto(tampon[:restant-nombre])
                            if not n:
                                raise OSError("fin de fichier prématurée")
                            nombre += n
                except OSError as e:
                    with verrou:
                        if p not in erreurs:
                            erreurs.add(p)
                            self._trace("poids", f"prélecture {p.name}: {e}")
                with verrou:
                    precedent = lus
                    lus += nombre
                    if lus//(16*2**30) > precedent//(16*2**30):
                        self._trace("poids", f"prélecture {lus/2**30:.1f}/{total/2**30:.1f} Gio. "
                                    f"{self._memoire_hote()}")

        with ThreadPoolExecutor(max_workers=8) as pool:
            for job in [pool.submit(lire) for _ in range(8)]:
                job.result()
        self._trace("poids", f"prélecture arrêtée à {lus/2**30:.2f}/{total/2**30:.2f} Gio "
                    f"après {time.monotonic()-debut:.1f} s. {self._memoire_hote()}")

    def arreter(self):
        proc = self.processus
        if proc is None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=5)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
        self.processus = None

    def _serveur(self, args, env, fin, etiquette):
        if time.monotonic() >= fin:
            raise TimeoutError(f"/health {etiquette}")
        self._trace("poids/CUDA", f"lancement {etiquette}")
        self.processus = subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          text=True, encoding="utf-8", errors="replace", start_new_session=True)
        threading.Thread(target=self._lire, args=(self.processus,"serveur"), daemon=True).start()
        while (restant := fin-time.monotonic()) > 0:
            if self.processus.poll() is not None:
                raise RuntimeError(f"SGLang {etiquette}, retour {self.processus.returncode}")
            try:
                with self.opener.open(f"http://127.0.0.1:{self.PORT}/health", timeout=min(1.5, restant)) as r:
                    maintenant = time.monotonic()
                    if r.status == 200 and maintenant < fin:
                        self.mode_actif = etiquette
                        self.demarrage_s = maintenant - self.origine
                        self.arret_prefetch.set()
                        self._trace("/health", f"200 {etiquette}")
                        self._trace("mémoire", self._memoire_hote())
                        return self
            except OSError:
                pass
            time.sleep(min(.4, max(0, fin-time.monotonic())))
        raise TimeoutError(f"/health {etiquette}")

    def demarrer(self):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1",self.PORT)) == 0:
                raise RuntimeError("Port SGLang occupé.")
        fin = self.origine+self.delai
        env = {k:v for k,v in os.environ.items() if k not in {"PYTHONPATH","UV_SYSTEM_PYTHON"}}
        env.update(UV_CACHE_DIR="/tmp/uv-cache", UV_LINK_MODE="copy", UV_OFFLINE="1",
                   UV_PYTHON_DOWNLOADS="never", PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", NO_PROXY="127.0.0.1,localhost",
                   PYTHONUNBUFFERED="1", UV_CONCURRENT_DOWNLOADS="12", UV_CONCURRENT_INSTALLS="8")
        slug=("albucino-qwen3.8-flash-next-w4a16-fp8ple" if self.fp8ple else
              "intel-qwen3.8-flash-next-w4a16-autoround")
        cible, brouillon = self._modeles(mtp=False,cible_slug=slug)
        if self.mtp:
            try:
                _, brouillon=self._modeles(mtp=True,cible_slug=slug)
            except (OSError,RuntimeError,ValueError,KeyError) as e:
                self._trace("repli", f"drafter indisponible avant chargement ({e})")
        copie = lecture = pool = None
        if self.poids_locaux:
            pool=ThreadPoolExecutor(max_workers=1)
            copie=pool.submit(self._copier_poids,(cible,brouillon))
        else:
            lecture=threading.Thread(target=self._prechauffer,args=((cible,brouillon),fin),daemon=True)
            lecture.start()
        try:
            venv = self._paquets(env, fin)
            if copie is not None:
                try:
                    cible,brouillon=copie.result(timeout=max(0,fin-time.monotonic()))
                except (RuntimeError,OSError,KeyError) as e:
                    if time.monotonic()>=fin:
                        raise
                    self._trace("poids", f"copie indisponible ({e}), montage d’origine")
                    self.poids_locaux=False
            self._trace("CUDA", "configuration du toolkit et des liens")
            self._cuda(venv,env)
            if brouillon is not None:
                try:
                    return self._serveur(self._arguments(venv,cible,brouillon),env,fin,"mtp")
                except (OSError,RuntimeError,ValueError,KeyError) as e:
                    self.arreter()
                    if time.monotonic() >= fin:
                        raise
                    self._trace("repli", f"MTP indisponible ({e}), relance sans drafter")
            return self._serveur(self._arguments(venv,cible,None),env,fin,"sans-mtp")
        except (OSError,RuntimeError):
            self.arreter()
            raise
        finally:
            self.arret_prefetch.set()
            self.roues_pretes.set()
            if lecture is not None:
                lecture.join(timeout=1)
            if pool is not None:
                pool.shutdown(wait=False,cancel_futures=True)
