"""Exécute les programmes de touches au rythme mural dans GameWorld."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import os
import sys
from time import perf_counter

from agent.phase10 import AgentPhase10
from agent.protocole import Observation
from harnais_local.chargeur import resoudre_donnees


class EntreesMural10:
    def __init__(self, page, largeur, hauteur, cles, souris):
        self.page = page
        self.largeur, self.hauteur = largeur, hauteur
        self.autorisees, self.souris = frozenset(cles), souris
        self.cles, self.boutons = set(), set()
        self.chemin = None
        self.tache = None
        self.fin_programme = 0.
        self.appliquees = Counter()
        self.erreur = None

    async def etat(self, etape):
        cles, boutons = set(etape.get("keys", ())), set(etape.get("buttons", ()))
        for c in sorted(self.cles-cles):
            await self.page.keyboard.up(c)
        for b in sorted(self.boutons-boutons):
            await self.page.mouse.up(button=b)
        if "x" in etape and "y" in etape:
            self.chemin = [etape["x"], etape["y"]]
            await self.page.mouse.move(*self.chemin)
            self.appliquees["mouvement_souris"] += 1
        for c in sorted(cles-self.cles):
            await self.page.keyboard.down(c)
            self.appliquees["appui"] += 1
        for b in sorted(boutons-self.boutons):
            await self.page.mouse.down(button=b)
            self.appliquees["bouton"] += 1
        self.cles, self.boutons = cles, boutons

    async def annuler(self):
        if self.tache is not None:
            self.tache.cancel()
            await asyncio.gather(self.tache,return_exceptions=True)
            self.tache = None

    def static(self, a):
        from gga.protocol import validate
        p = validate(a.tool,a.params,self.largeur,self.hauteur)
        if a.tool=="sequence":
            e=[{**s,"duration_ms":s.get("duration_ms", 50*s.get("duration_frames",0))} for s in p["steps"]]
        elif a.tool=="press_key":
            e=[{"keys":[p["key"]],"duration_ms":p.get("hold_ms",100)},{"duration_ms":0}]
        elif a.tool=="hold_keys":
            e=[{"keys":p["keys"],"duration_ms":p["duration_ms"]},{"duration_ms":0}]
        elif a.tool=="click":
            e=[{"x":p["x"],"y":p["y"],"buttons":[p.get("button","left")],"duration_ms":50},{"duration_ms":0}]
        elif a.tool=="move":
            e=[{**p,"duration_ms":0}]
        elif a.tool=="wait":
            e=[{"duration_ms":p.get("duration_ms",100)}]
        else:
            raise ValueError("Outil absent de l'adaptateur GameWorld.")
        for s in e:
            if not set(s.get("keys",())).issubset(self.autorisees):
                raise ValueError("Touche absente du contrat GameWorld.")
            if (s.get("buttons") or "x" in s) and not self.souris:
                raise ValueError("Pointeur absent du contrat GameWorld.")
        return e

    async def envoyer(self, action):
        if action.tool=="skip":
            return {"tool":"skip","ok":True}
        try:
            etapes=self.static(action)
        except ValueError as e:
            return {"tool":action.tool,"ok":False,"error":str(e)[:120]}
        await self.annuler()
        origine=perf_counter()
        self.fin_programme=origine+sum(p["duration_ms"] for p in etapes)/1000
        try:
            await self.etat(etapes[0])
        except Exception as e:
            return {"tool":action.tool,"ok":False,"error":str(e)[:120]}
        self.appliquees[action.tool]+=1
        async def jouer():
            limite=origine
            precedent=etapes[0]
            try:
                for e in etapes[1:]:
                    limite+=precedent["duration_ms"]/1000
                    await asyncio.sleep(max(0.,limite-perf_counter()))
                    await self.etat(e)
                    precedent=e
                await asyncio.sleep(max(0.,self.fin_programme+10-perf_counter()))
                await self.etat({})
            except (OSError,RuntimeError) as e:
                self.erreur=str(e)[:120]
        self.tache=asyncio.create_task(jouer())
        return {"tool":action.tool,"ok":True}

    async def fermer(self):
        await self.annuler()
        await self.etat({})


async def episode_mural10(nom, tache_id, graine, fabrique, budget, cadence, port):
    from catalog.games import load_game
    from catalog.tasks import load_task
    from env import BrowserConfig, BrowserGameManager, build_game_state_tracker, build_task_evaluator
    from env.game_launcher import GameLauncher, append_url_suffix
    from playwright.async_api import Error as PlaywrightError
    from gga.protocol import tools

    jeu, tache = load_game(nom), load_task(nom,tache_id)
    role=jeu.game_roles[0]
    jeu_http=GameLauncher(nom,port=port)
    adresse=append_url_suffix(jeu_http.start(),tache.game_url_suffix)
    controleur=fabrique()
    cfg=BrowserConfig(game_url=adresse,width=jeu.width,height=jeu.height,random_seed=graine,
                      headless=True,speed_multiplier=jeu.speed_multiplier)
    tracker=build_game_state_tracker()
    juge=build_task_evaluator(evaluator_config=tache.evaluator_config)
    commandes=role.prompt.computer_use_controls_section
    brief=jeu.game_rules+"\nPublic task objective: "+tache.task_prompt
    infos={"width":jeu.width,"height":jeu.height,"description":brief,"controls":commandes}
    outils=tools(jeu.width,jeu.height)
    compte=Counter()
    score={}
    precedent={}
    latences=[]
    activite=0
    capture_action=[]
    erreurs={}
    try:
        async with BrowserGameManager(cfg) as navigateur:
            if not await navigateur.wait_until_actionable(stage="phase10",timeout_s=28):
                raise RuntimeError("Le navigateur n'a pas présenté de jeu actif.")
            reset=await navigateur.page.evaluate("(seed) => window.gameAPI.reset({seed})",graine)
            if not isinstance(reset,dict) or not reset.get("ok"):
                raise RuntimeError("Le reset natif n'a pas été confirmé.")
            if not await navigateur.wait_until_actionable(stage="apres_reset_phase10",timeout_s=22):
                raise RuntimeError("Jeu non actif après le reset.")
            depart=await tracker.snapshot(navigateur.page)
            if depart.state.get("seed")!=graine:
                raise RuntimeError("Graine native différente du protocole.")
            entrees=EntreesMural10(navigateur.page,jeu.width,jeu.height,role.controls.allowed_keys,
                                  role.controls.allow_clicks)
            chrono=perf_counter()
            pointeur_precedent=None
            try:
                for i in range(budget):
                    point=chrono+i*cadence
                    await asyncio.sleep(max(0.,point-perf_counter()))
                    if perf_counter()>=point+cadence:
                        compte["creneaux_sautes"]+=1
                        continue
                    capture_s=perf_counter()
                    jpeg=await navigateur.page.screenshot(type="jpeg",quality=84,timeout=6000)
                    programme=max(0.,entrees.fin_programme-perf_counter())
                    actif=bool(entrees.cles or entrees.boutons or (
                          pointeur_precedent is not None and entrees.chemin!=pointeur_precedent))
                    activite+=actif
                    pointeur_precedent=entrees.chemin
                    o=Observation(jpeg, i*cadence,info=infos,last_action=precedent,program_left_s=programme,
                                  held={"keys":sorted(entrees.cles),"buttons":sorted(entrees.boutons),
                                        "pointer":entrees.chemin},frame=i)
                    tic=perf_counter()
                    a=await asyncio.to_thread(controleur.step,o,outils)
                    latences.append((perf_counter()-tic)*1000)
                    precedent=await entrees.envoyer(a)
                    capture_action.append((perf_counter()-capture_s)*1000)
                    compte["decisions"]+=1
                    compte["refus"]+=not precedent["ok"]
                    compte[a.meta.get("phase",a.tool)]+=1
                    if not precedent["ok"]:
                        raison=precedent.get("error","refus")
                        erreurs[raison]=erreurs.get(raison,0)+1
                    etat=await tracker.snapshot(navigateur.page)
                    verdict=await juge(state=etat.state,step_index=i+1,metrics=score)
                    score=dict(verdict.metrics or {})
                    if verdict.should_stop or verdict.should_reset:
                        break
            finally:
                await entrees.fermer()
            appliquees=dict(entrees.appliquees)
    except (RuntimeError,ValueError,PlaywrightError,OSError) as e:
        return {"jeu":nom,"tache":tache_id,"graine":graine,"erreur":str(e).splitlines()[0][:230]}
    finally:
        jeu_http.stop()
        if getattr(controleur,"executant",None):
            controleur.executant.shutdown(wait=True,cancel_futures=True)
    return {"jeu":nom,"tache":tache_id,"graine":graine,"progression":score.get("progress"),"score":score.get("score"),
            "compteurs":dict(compte),"erreurs_actions":erreurs,"entrees":appliquees,"captures_actives":activite,
            "step_ms":latences,"capture_action_ms":capture_action,
            "acteur":dict(getattr(controleur,"statistiques",{})),
            "inference_ms":list(getattr(controleur,"latences_inference_ms",())),
            "age_application_ms":list(getattr(controleur,"ages_application_ms",())),
            "reponses_invalides":list(getattr(controleur,"reponses_invalides",())),
            "erreurs_vlm":list(getattr(controleur,"erreurs_vlm",()))}


def phase8_exact10(source, *, coach=None):
    import ast
    import types
    rep=json.loads((source/"kernel-metadata.json").read_bytes())
    n=json.loads((source/rep["code_file"]).read_bytes())
    cellule=next(c for c in n["cells"] if c["id"]=="gga-agent")
    code=ast.literal_eval(ast.parse("".join(cellule["source"])).body[0].value)
    mod=types.ModuleType("gga_phase8_exact_pour_phase10")
    sys.modules[mod.__name__]=mod
    exec(compile(code, "agent_phase8_officiel.py", "exec"),vars(mod))
    def fabrique():
        a=mod.Agent()
        if coach is not None:
            a.coach=lambda *args: mod.lire_plan(coach.conseil_phase8_brut(*args))
            a.executant=ThreadPoolExecutor(max_workers=1)
        return a
    return fabrique


def main():
    from agent.vlm_phase10 import LlamaVLM10
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gameworld",type=Path,required=True)
    p.add_argument("--phase8",type=Path,required=True)
    p.add_argument("--sortie",type=Path,required=True)
    p.add_argument("--endpoint",default="http://127.0.0.1:19011")
    p.add_argument("--port",type=int,default=8810)
    p.add_argument("--mode",choices=("controle","gpu"),default="controle")
    a=p.parse_args()
    resoudre_donnees()
    source,phase8,sortie=(x.resolve() for x in (a.gameworld,a.phase8,a.sortie))
    plan=json.loads(Path(__file__).with_name("protocole_phase10_gameworld.json").read_bytes())
    os.chdir(source)
    sys.path.insert(0,str(source))
    if a.mode=="controle":
        backend=LlamaVLM10(a.endpoint)
        refere=phase8_exact10(phase8,coach=backend)
    else:
        from agent.vlm_phase10 import charger_backend10
        backend=charger_backend10()
        refere=phase8_exact10(phase8)
    acteurs={"phase8":refere,"phase10":lambda:AgentPhase10(backend)}
    essais=[]
    for j,(jeu,tache,graine) in enumerate(plan["cas"]):
        for nom in tuple(acteurs)[::(-1 if j%2 else 1)]:
            cas=asyncio.run(episode_mural10(jeu,tache,graine,acteurs[nom],plan["budget_decisions"],
                                          plan["cadence_s"],a.port))
            cas["politique"]=nom
            essais.append(cas)
            sortie.write_text(json.dumps({"protocole":plan,"mode":a.mode,"essais":essais},
                                         ensure_ascii=False,indent=2)+"\n",encoding="utf8")
            print(nom,jeu,cas.get("progression"),cas.get("erreur"),cas.get("compteurs"),flush=True)


if __name__=="__main__":
    main()
