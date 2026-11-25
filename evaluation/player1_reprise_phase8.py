"""Control experiment for asynchronous Player-1 advice on independent games."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from agent.commandes_phase7 import capacites_publiques
from agent.candidat_phase4 import touches_interception
from agent.protocole import Action
from evaluation import leaderboard_local
from evaluation.phase4_gameworld import mesurer
from evaluation.phase7_modeles import ActeurLocalRT, demander_modele
from evaluation.revisions_phase8 import revision_phase8
from outils.lancer_shinka_phase2 import attendre


@dataclass(frozen=True)
class DemandeConseil:
    capture_s: float
    commande_acquittee: str | None
    travail: object


class HybrideCalibre:
    """An accepted asynchronous suggestion can replace at most one current decision."""
    def __init__(self, acteur, base, pool, delai_ms, placebo=False):
        self.acteur, self.base, self.pool = acteur, base, pool
        self.delai_ms, self.placebo = delai_ms, placebo
        self.demande = None
        self.historique = deque(maxlen=4)
        self.commandes = deque(maxlen=3)

    def __call__(self, obs, outils):
        reference = self.acteur.step(obs, outils)
        resultat = reference
        phase = reference.meta.get("phase")
        precedente = obs.last_action.get("appliquee") if obs.last_action.get("ok") else None
        if precedente is not None:
            self.commandes.append(precedente)
        capacites = capacites_publiques(str(obs.info.get("controls", "")))
        conseillable = phase in {"navigation","attente","commande_repli"} and not touches_interception(obs.info)
        demande = self.demande
        statut, age = None, None
        if demande and demande.travail.done():
            self.demande = None
            age = 1000 * (obs.elapsed_s-demande.capture_s)
            try:
                outil, cle, duree = demande.travail.result()
            except (OSError,TypeError,ValueError,KeyError,IndexError,AttributeError):
                statut = "invalide"
            else:
                if age < 0 or age > self.delai_ms:
                    statut = "perime"
                elif not conseillable or obs.program_left_s > 0 or obs.held.get("keys"):
                    statut = "competence_protegee"
                elif cle is not None and not capacites.permet(cle):
                    statut = "hors_liste"
                elif (cle is not None and precedente and precedente != demande.commande_acquittee
                      and self.commandes.count(precedente) >= 2 and precedente != cle):
                    statut = "engagement_change"
                else:
                    params = {"key":cle,"hold_ms":duree} if cle is not None else {"duration_ms":duree}
                    if outil == reference.tool and (cle is None or cle == reference.params.get("key")):
                        statut = "identique"
                    elif self.placebo:
                        statut = "placebo"
                    else:
                        statut = "applique"
                        resultat = Action(outil,params,{**reference.meta,"phase":"player1_substitution"})
        if self.demande is None and capacites.touches:
            ancien = self.historique[0] if self.historique and len(self.historique) >= 2 else None
            tache = self.pool.submit(demander_modele,self.base,"Player-1-9B",obs,ancien,precedente or "wait",capacites.touches)
            self.demande = DemandeConseil(obs.elapsed_s,precedente,tache)
        self.historique.append(obs.image)
        if statut is not None:
            resultat.meta.update(statut_conseil=statut, age_conseil_ms=age)
        return resultat


def ouvrir_serveur(exe, modeles, template, port):
    args=[str(exe),"-m",modeles["modele"],"--mmproj",modeles["projecteur"],"--alias","joueur",
          "--host","127.0.0.1","--port",str(port),"-c","3072","-ngl","99","--parallel","1",
          "--cache-ram","0","--image-max-tokens","256","--jinja","--chat-template-file",str(template)]
    opts={"creationflags":subprocess.CREATE_NO_WINDOW} if os.name=="nt" else {}
    return subprocess.Popen(args,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,**opts)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("gameworld","serveur","template","config","sortie"):
        p.add_argument("--"+x,type=Path,required=True)
    p.add_argument("--port",type=int,required=True)
    a=p.parse_args()
    cfg=json.loads(Path(__file__).with_name("protocole_reprise_phase8.json").read_bytes())["player1"]
    source,sortie=a.gameworld.resolve(strict=True),a.sortie.resolve()
    modele=next(x for x in json.loads(a.config.read_bytes()) if x["nom"]=="Player-1-9B")
    serveur,template=a.serveur.resolve(strict=True),a.template.resolve(strict=True)
    leaderboard_local.RACINE=Path(os.environ.get("GGA_REPO_SOURCE",leaderboard_local.RACINE))
    champion,empreinte=revision_phase8("champion")
    os.chdir(source)
    sys.path.insert(0,str(source))
    with socket.socket() as reserv:
        reserv.bind(("127.0.0.1",0))
        port=reserv.getsockname()[1]
    base=f"http://127.0.0.1:{port}"
    commence=perf_counter()
    processus=ouvrir_serveur(serveur,modele,template,port)
    resultats=[]
    try:
        attendre(base,processus)
        demarrage=perf_counter()-commence
        with ThreadPoolExecutor(max_workers=1) as pool:
            def historique(hybride):
                a=ActeurLocalRT(base,modele["nom"],pool,False)
                a.hybride=champion() if hybride else None
                return a
            def fabriquer(n):
                if n=="champion":
                    return champion().step
                if n in {"player1_seul","hybride_historique"}:
                    return historique(n=="hybride_historique")
                return HybrideCalibre(champion(),base,pool,cfg["fraicheur_max_ms"],n=="hybride_placebo")
            for j,(jeu,tache,graines) in enumerate(cfg["jeux"]):
                for k,graine in enumerate(graines):
                    i=(2*j+k)%len(cfg["modes"])
                    ordre=cfg["modes"][i:]+cfg["modes"][:i]
                    variantes={n:(lambda _,n=n:fabriquer(n)) for n in ordre}
                    try:
                        d=asyncio.run(mesurer(source,jeu,[graine],cfg["budget"],[tache],ordre,a.port,
                                              True,True,variantes,horloge=True))
                    except (RuntimeError,ValueError,KeyError) as exc:
                        resultats.append({"jeu":jeu,"tache":tache,"graine":graine,"erreur":str(exc)[:500]})
                    else:
                        for e in d["episodes"]:
                            e["conseils"]=dict(Counter(t["conseil"] for t in e["trace"] if t.get("conseil")))
                        resultats.append(d)
                    sortie.write_text(json.dumps({"configuration":cfg,"champion_code_sha256":empreinte,
                                    "demarrage_s":demarrage,"bancs":resultats},ensure_ascii=False,indent=2)+"\n",
                                    encoding="utf8")
    finally:
        if processus.poll() is None:
            processus.terminate()
            try:
                processus.wait(timeout=8)
            except subprocess.TimeoutExpired:
                processus.kill()
                processus.wait(timeout=8)


if __name__=="__main__":
    main()
