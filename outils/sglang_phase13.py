"""Bounded checkpoint read-ahead and selective cache release for Phase 13."""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from pathlib import Path

from outils.sglang_phase11 import SGLangLocal11


PROGRES13 = re.compile(r"Loading safetensors checkpoint shards:.*?\|\s*(\d+)/(\d+)")
FENETRE13 = 4
BLOC13 = 32*2**20


def shards13(modele):
    index = json.loads((modele/"model.safetensors.index.json").read_text(encoding="utf-8"))
    return [modele/nom for nom in sorted(set(index["weight_map"].values()))]


def est_ple13(path):
    return path.name.startswith("model-plefp8-")


def evincer13(paths, os_api=os):
    resultat = {"shards": 0, "octets": 0, "erreurs": []}
    for path in paths:
        if est_ple13(path):
            continue
        try:
            with path.open("rb", buffering=0) as f:
                os_api.posix_fadvise(f.fileno(), 0, 0, os_api.POSIX_FADV_DONTNEED)
            resultat["shards"] += 1
            resultat["octets"] += path.stat().st_size
        except (AttributeError, OSError) as e:
            resultat["erreurs"].append(f"{path.name}: {e}")
    return resultat


def memoire13(cgroup=Path("/sys/fs/cgroup")):
    mesures = {}
    for nom in ("memory.current", "memory.peak", "memory.max"):
        try:
            mesures[nom] = int((cgroup/nom).read_text())/2**30
        except (OSError, ValueError):
            continue
    try:
        stat = {k: int(v)/2**30 for k,v in
                (ligne.split() for ligne in (cgroup/"memory.stat").read_text().splitlines())}
        mesures.update({k:stat[k] for k in ("anon","file","shmem","unevictable") if k in stat})
    except (OSError, ValueError):
        pass
    return mesures


class SGLangLocal13(SGLangLocal11):
    def __init__(self, *, delai=780):
        super().__init__(delai=delai, mtp=True, poids_locaux=False, fp8ple=True)
        self.log = self.log.with_name("phase13-sglang.log")
        self.condition13 = threading.Condition()
        self.charge13 = 0
        self.shards13 = ()
        self.prefetch_fini13 = threading.Event()
        self.ram13 = {}

    def _paquets(self, env, echeance):
        venv = super()._paquets(env, echeance)
        for dossier in (self.dossier/"wheels", Path(env["UV_CACHE_DIR"])):
            if dossier.is_dir():
                shutil.rmtree(dossier)
                self._trace("roues", f"cache temporaire libéré: {dossier}")
        return venv

    def _arguments(self, venv, cible, brouillon):
        args = super()._arguments(venv, cible, brouillon)
        # The separate four-shard window replaces the loader's competing reader.
        args.remove("--weight-loader-prefetch-checkpoints")
        i = args.index("--weight-loader-prefetch-num-threads")
        del args[i:i+2]
        return args+["--enable-strict-thinking"]

    def _lire(self, proc, phase):
        for ligne in proc.stdout:
            if phase == "serveur" and (m := PROGRES13.search(ligne)):
                lus, total = map(int, m.groups())
                with self.condition13:
                    if total == 25 or total == 2 and self.charge13 >= 25:
                        self.charge13 = max(self.charge13, lus + (25 if total == 2 else 0))
                        self.condition13.notify_all()
            self._trace(phase, ligne.rstrip())

    def _prechauffer(self, sources, fin):
        try:
            if not self.roues_pretes.wait(timeout=max(0, fin-time.monotonic())):
                return
            self.shards13 = tuple(path for modele in sources if modele is not None for path in shards13(modele))
            nb_ple = sum(est_ple13(path) for path in self.shards13)
            self._trace("poids", f"fenêtre {FENETRE13} shards, {len(self.shards13)} connus ({nb_ple} PLE protégés)")
            travaux = iter((i,path,offset,min(BLOC13,taille-offset)) for i,path in enumerate(self.shards13)
                           for taille in (path.stat().st_size,) for offset in range(0,taille,BLOC13))
            suivant = next(travaux, None)

            def lire():
                nonlocal suivant
                tampon = bytearray(BLOC13)
                while not self.arret_prefetch.is_set() and time.monotonic() < fin:
                    with self.condition13:
                        if suivant is None:
                            return
                        if suivant[0] >= self.charge13+FENETRE13:
                            self.condition13.wait(timeout=.15)
                            continue
                        i,path,offset,n = suivant
                        suivant = next(travaux,None)
                        if i < self.charge13:
                            continue
                    try:
                        with path.open("rb",buffering=0) as f:
                            f.seek(offset)
                            if f.readinto(memoryview(tampon)[:n]) != n:
                                self._trace("poids", f"lecture partielle {path.name}")
                    except OSError as e:
                        self._trace("poids", f"prélecture {path.name}: {e}")

            fils = [threading.Thread(target=lire,daemon=True) for _ in range(8)]
            for f in fils:
                f.start()
            for f in fils:
                f.join(timeout=max(0,fin-time.monotonic()))
        finally:
            self.prefetch_fini13.set()

    def demarrer(self):
        super().demarrer()
        with self.condition13:
            self.condition13.notify_all()
        self.prefetch_fini13.wait(timeout=2)
        avant = memoire13()
        tailles = {k:sum(p.stat().st_size for p in self.shards13 if est_ple13(p) == v)
                   for k,v in (("ple",True),("gpu_et_mtp",False))}
        evictions = evincer13(self.shards13) if self.prefetch_fini13.is_set() else {
            "shards":0, "octets":0, "erreurs":["prélecture non terminée"]}
        apres = memoire13()
        self.ram13 = {"avant":avant,"apres":apres,"evictions":evictions,
                      "shards":len(self.shards13), "octets_indexes":tailles}
        self._trace("mémoire", json.dumps(self.ram13,ensure_ascii=False))
        return self
