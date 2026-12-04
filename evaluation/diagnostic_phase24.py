"""Score the four official examples on Windows against a temporary private HF Job."""
import argparse
import json
import os
from pathlib import Path
import re
from statistics import fmean
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from evaluation.bench_hf_rtx6000 import Log, LocalInference, PORT_DIAGNOSTIC24, digest, load_agent, write_json
from harnais_local.chargeur import resoudre_donnees


def connexion(billet):
    info=json.loads(billet.read_bytes())
    ident=re.search(r"\bid=([0-9a-f]{24})\b", info["launch_output"])
    if not ident or not info.get("port_prive") or not info["run_id"].startswith(("24-public-", "25-public-")):
        raise ValueError("An authenticated diagnostic job is required")
    racine=f"https://{ident[1]}--{PORT_DIAGNOSTIC24}.hf.jobs"
    token=os.environ["HF_TOKEN"]
    opener=build_opener(ProxyHandler({}))

    def envoyer(chemin, data=None, timeout=12.):
        req=Request(racine+chemin,data=data,headers={"Authorization":f"Bearer {token}",
                                                   "Content-Type":"application/json"})
        return opener.open(req,timeout=timeout)

    return envoyer, info


def diagnostic(billet, sorties, *, graine=40510):
    donnees=resoudre_donnees()
    from gga.game import Game
    from evaluation.score_public_phase13 import JEUX_SCORE13, ScoreCave13, hud_cave13, installer_lecteurs13, score_jeu13
    from notebooks.generer_phase24 import code24

    envoyer, info=connexion(billet)
    # The browser subprocess never needs this credential.
    del os.environ["HF_TOKEN"]
    sorties.mkdir(parents=True,exist_ok=True)
    phase25=info["run_id"].startswith("25-public-")
    arm="25-final" if phase25 else "24-final"
    if phase25:
        from notebooks.generer_phase25 import code25

        source=code25(mode_reflechi=info["mode_reflechi25"]).encode()
    else:
        source=code24(memoire_visuelle_blocs=info["memoire_visuelle_blocs"],final=True).encode()
    empreinte=digest(source)
    if empreinte!=info["sources_sha256"][arm]:
        raise ValueError("The diagnostic must use the exact bundled candidate")
    (sorties/f"{arm}.py").write_bytes(source)
    fin=time.monotonic()+660.
    while True:
        try:
            with envoyer("/health",timeout=8.) as res:
                if res.status==200:
                    break
        except (URLError,TimeoutError):
            pass
        if time.monotonic()>=fin:
            raise TimeoutError("The private diagnostic model did not start")
        time.sleep(8.)
    installer_lecteurs13(donnees,lire_etages=True)
    os.environ["GGA_SEED"]=str(graine)
    rapport={"revision":info["revision"],"sha256_agent":empreinte,"graine":graine,
             "duree_s":120,"transport":"HTTP privé, partie SDK locale, latence réseau incluse",
             "episodes":[]}
    actions=Log(sorties/"ticks.jsonl")
    try:
        for jeu in sorted(JEUX_SCORE13):
            ident=f"{arm}/{jeu}/{graine}"
            transport=LocalInference(ident,Log(sorties/"calls.jsonl"))
            transport.open=lambda req,timeout: envoyer("/v1/chat/completions",req.data,timeout)
            agent=load_agent(sorties,arm,empreinte,transport)
            instance=Game(jeu)
            cave=ScoreCave13() if jeu=="cavebots" else None
            episode={"jeu":jeu,"id":ident,"decisions":0,"refus_sdk":0,"exceptions":0}
            try:
                instance.initialize({"minutes":2,"wall_s":175})
                outils=instance.tools()
                while not instance.is_terminal():
                    obs=instance.get_observation()
                    if instance.is_terminal() or not obs.info.get("remaining_s"):
                        break
                    transport.t=obs.elapsed_s
                    if cave and obs.image:
                        cave.observer(obs.elapsed_s,hud_cave13(obs.image))
                    temps=time.monotonic()
                    action=agent.step(obs,outils)
                    duree=(time.monotonic()-temps)*1000
                    retour=instance.handle_tool(action.tool,action.params)
                    refuse=(retour.get("accepted") is False or retour.get("ok") is False) and not instance.is_terminal()
                    episode["decisions"]+=1
                    episode["exceptions"]+=action.meta.get("phase22")=="erreur"
                    episode["refus_sdk"]+=refuse
                    actions.add({"episode":ident,"t":transport.t,"tool":action.tool,
                                                   "params":action.params,"meta":action.meta,"refused":refuse,
                                                   "step_ms":duree})
                episode.update(score=score_jeu13(instance,cave,120),t_s=transport.t,stats=agent.bilan25() if phase25 else agent.bilan22())
            finally:
                instance.stop()
                for travail in ((agent.coach,agent.job25) if phase25 else (agent.stratege24,agent.job24)):
                    if travail.fil is not None:
                        travail.fil.join(25)
            rapport["episodes"].append(episode)
            write_json(sorties/"diagnostic-public.json",rapport)
        bornes=[e["score"].get("normalized_bounds") for e in rapport["episodes"]]
        if all(bornes):
            rapport["P_120s"]=[fmean(b[i] for b in bornes) for i in (0,1)]
        write_json(sorties/"diagnostic-public.json",rapport)
    finally:
        try:
            with envoyer("/finish",b""):
                pass
        except URLError:
            pass  # The HF hard timeout also terminates this job.
    return rapport


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("billet",type=Path)
    parser.add_argument("sorties",type=Path)
    args=parser.parse_args()
    print(json.dumps(diagnostic(args.billet,args.sorties),ensure_ascii=False))
