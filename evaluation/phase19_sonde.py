"""Phase 19 probe: one-line latency against the SDK grid, real SDK age, and controllers written by the 125B."""
from __future__ import annotations

import io
import json
import os
import random
import threading
import time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from PIL import Image

from evaluation.phase18_sonde import (
    LIGNE18, RESERVE18, SGLangSonde18, Surveillance18, capturer18, centiles18, contexte18, corps_acteur18, flux18,
    geste18, metriques18, qualite18, rendre18,
)


COTES19 = (448, 576, 768)
SEUIL19_MS = 130.
GRILLE19_MS = 200.
IMAGE19_MS = 50.
JETONS19 = 16
INSTANTS19 = (1.2, 9., 20.)
GRAINE19 = 19031
BOUCLE19_S = 25.
DEMARRAGE_COMPLET19_S = 540.
MESURES19 = ("ligne", "ligne18", "synthese", "boucle", "qualite")
MESURES_REDUITES19 = ("ligne", "ligne18", "qualite")


def ligne_corps19(contexte, image, tour, modele, *, jetons=JETONS19):
    """The production actor prompt, without schema, answering one line of at most `jetons` tokens."""
    corps = corps_acteur18(contexte, image, tour, modele)
    corps.pop("response_format")
    corps.update(max_tokens=jetons, stop=["\n"])
    corps["messages"][0]["content"] = LIGNE18+"\n"+contexte["commun"]
    return corps


def intentions19(texte, contexte):
    """Split a one-line reply into legal intents. None when any intent is illegal or the line is empty."""
    morceaux = [m.strip() for m in texte.strip().splitlines()[0].split(";")] if texte.strip() else []
    morceaux = [m for m in morceaux if m][:3]
    if not morceaux:
        return None
    if morceaux == ["wait"]:
        return ["wait"]
    if all(m != "wait" and contexte["grammaire"].fullmatch(m) for m in morceaux):
        return morceaux
    return None


def resume19(mesures, cle="complet_ms"):
    valeurs = [m[cle] for m in mesures if m.get(cle) is not None]
    return {**centiles18(valeurs), "sous_130ms": sum(v < SEUIL19_MS for v in valeurs)/len(valeurs) if valeurs else None}


def lignes19(opener, url, modele, captures, contextes, images, ref, *, cotes=COTES19, passes=2):
    """Sequential one-line replies per image size: latency, tokens, and the share of legal intents."""
    resultat = {}
    for cote in cotes:
        mesures, erreurs = [], []
        for passe in range(passes):
            for i, fiche in enumerate(captures):
                contexte = contextes[fiche["jeu"]]
                image = rendre18(images[fiche["fichier"]], cote, grille=contexte["pointeur"])
                try:
                    m = flux18(opener, url, ligne_corps19(contexte, image, 200*passe+i, modele), ref)
                    m["legal"] = intentions19(m["texte"], contexte) is not None
                    mesures.append(m)
                except Exception as exc:
                    erreurs.append(f"{type(exc).__name__}: {exc}"[:160])
        prompt = sum(m["tokens_prompt"] for m in mesures)
        resultat[str(cote)] = {
            "premier_token_ms": resume19(mesures, "premier_token_ms"), "complet_ms": resume19(mesures),
            "tokens_prompt_median": centiles18([m["tokens_prompt"] for m in mesures])["p50"],
            "tokens_sortie_median": centiles18([m["tokens_sortie"] for m in mesures])["p50"],
            "fraction_cache": sum(m["tokens_cache"] for m in mesures)/prompt if prompt else None,
            "legales": sum(m["legal"] for m in mesures)/len(mesures) if mesures else None,
            "tronquees": sum(m["finish"] == "length" for m in mesures), "erreurs": erreurs[:6],
            "exemples": [m["texte"][:60] for m in mesures[:8]]}
    return resultat


def meilleure_cote19(lignes):
    """The image size with the lowest median full reply, the ties going to the larger size."""
    candidates = [(v["complet_ms"]["p50"], -int(c)) for c, v in lignes.items() if v["complet_ms"]["p50"] is not None]
    return -min(candidates)[1] if candidates else 576


class Acteur19:
    """Background actor that keeps one one-line request in flight, to load the first server slot."""

    def __init__(self, opener, url, modele, captures, contextes, images, ref, cote):
        self.args = (opener, url, modele, captures, contextes, images, ref, cote)
        self.mesures, self.erreurs = [], []
        self.arret = threading.Event()
        self.fil = threading.Thread(target=self._boucle, daemon=True)

    def _boucle(self):
        opener, url, modele, captures, contextes, images, ref, cote = self.args
        tour = 0
        while not self.arret.is_set():
            fiche = captures[tour % len(captures)]
            contexte = contextes[fiche["jeu"]]
            image = rendre18(images[fiche["fichier"]], cote, grille=contexte["pointeur"])
            try:
                self.mesures.append(flux18(opener, url, ligne_corps19(contexte, image, 3000+tour, modele), ref))
            except Exception as exc:
                self.erreurs.append(f"{type(exc).__name__}: {exc}"[:160])
                self.arret.wait(.3)
            tour += 1

    def __enter__(self):
        self.fil.start()
        return self

    def __exit__(self, *exc):
        self.arret.set()
        self.fil.join(timeout=30)

    def bilan(self):
        return {"complet_ms": resume19(self.mesures), "premier_token_ms": resume19(self.mesures, "premier_token_ms"),
                "erreurs": self.erreurs[:6]}


def architecte19(ref, url, modele, journal):
    """The Phase 17C controller architect, served by the probed 125B instead of the 27B Inkling server."""

    class Architecte19(ref.Architecte17C):
        def __init__(self):
            super().__init__()
            self.url = url

        def request(self, text, images, limit, schema=None):
            data = {"model": modele, "temperature": 0, "max_tokens": limit,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "user", "content": [{"type": "text", "text": text}, *images]}]}
            if schema:
                data["response_format"] = {"type": "json_schema", "json_schema": {
                    "name": "bounded_controller", "strict": True, "schema": schema}}
            debut = time.perf_counter()
            entree = {"tokens_limite": limit}
            try:
                requete = Request(self.url, data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
                with self.opener.open(requete, timeout=90) as reponse:
                    valeur = json.load(reponse)
                choix = valeur["choices"][0]
                usage = valeur.get("usage") or {}
                entree.update(finish=choix.get("finish_reason"), tokens_sortie=int(usage.get("completion_tokens") or 0),
                              tokens_prompt=int(usage.get("prompt_tokens") or 0))
                if choix.get("finish_reason") == "length":
                    raise ValueError("Architect output was truncated")
                return choix["message"].get("content") or ""
            except Exception as exc:
                entree["erreur"] = f"{type(exc).__name__}: {exc}"[:200]
                raise
            finally:
                entree["ms"] = 1000*(time.perf_counter()-debut)
                journal.append(entree)

    return Architecte19()


def capturer19(dossier, jeux, ouvrir, ref, *, instants=INSTANTS19, graine=GRAINE19):
    """Real frames at fixed game times plus, per game, the acknowledged timeline the controller synthesis needs."""
    dossier.mkdir(parents=True, exist_ok=True)
    fiches, rejeux = [], {}
    for jeu in jeux:
        os.environ["GGA_SEED"] = str(graine)
        rng = random.Random(graine)
        partie = ouvrir(jeu)
        rejeu = ref.Capture17C()
        try:
            partie.initialize({"minutes": (instants[-1]+4)/60, "wall_s": instants[-1]+90})
            restants, tour, direction = list(instants), 0, None
            while restants and not partie.is_terminal():
                obs = partie.get_observation()
                if partie.is_terminal() or obs.info.get("remaining_s") == 0:
                    break
                largeur, hauteur = int(obs.info.get("width", 1600)), int(obs.info.get("height", 1000))
                if obs.image:
                    rejeu.ajouter(obs.elapsed_s, obs.image, direction)
                    if obs.elapsed_s >= restants[0]:
                        fichier = dossier/f"{jeu}-{len(instants)-len(restants)}.jpg"
                        fichier.write_bytes(obs.image)
                        fiches.append({"fichier": fichier.name, "jeu": jeu, "t_s": obs.elapsed_s, "width": largeur,
                                       "height": hauteur, "description": str(obs.info.get("description", "")),
                                       "controls": str(obs.info.get("controls", ""))})
                        restants.pop(0)
                if obs.program_left_s <= .05:
                    outil, params = geste18(tour, largeur, hauteur, rng)
                    recu = partie.handle_tool(outil, params)
                    tour += 1
                    direction = (ref.direction16([params["key"]]) if outil == "press_key" and recu.get("ok") is not False
                                 else None)
                else:
                    partie.handle_tool("skip", {})
        except Exception as exc:
            fiches.append({"jeu": jeu, "erreur": f"{type(exc).__name__}: {exc}"[:300]})
        finally:
            partie.stop()
        rejeux[jeu] = rejeu
    (dossier/"index.json").write_text(json.dumps(fiches, ensure_ascii=False, indent=2), encoding="utf8")
    return [f for f in fiches if "fichier" in f], rejeux


def synthese19(opener, url, modele, captures, contextes, images, ref, outils, rejeux, *, cote):
    """Per game: the 125B writes a bounded controller on the second slot while the actor keeps the first busy."""
    resultat = {"jeux": {}}
    briefs = {f["jeu"]: f for f in captures}
    with Acteur19(opener, url, modele, captures, contextes, images, ref, cote) as acteur:
        for jeu, rejeu in rejeux.items():
            if jeu not in briefs:
                continue
            fiche = briefs[jeu]
            journal, bilan = [], {"observations": len(rejeu.observations)}
            debut = time.perf_counter()
            try:
                cap, ops = ref.capacites13b(fiche["controls"], fiche["description"], outils(fiche["width"], fiche["height"]))
                lag = ref.lag17c(rejeu)
                echantillon = rejeu.preparer(lag)
                if echantillon is None:
                    raise ValueError("Trop peu d'observations pour la synthèse")
                brief = fiche["description"]+"\n"+fiche["controls"]
                pilote, essais, ms = ref.synthese17c(architecte19(ref, url, modele, journal), *echantillon, cap, dict(ops),
                                                     (fiche["width"], fiche["height"]), brief)
                bilan.update(lag=lag, valide=pilote is not None, validation_ms=ms,
                             essais=[{"valide": bool(e.get("valide")), "mode": e.get("mode"),
                                      "diagnostic": str(e.get("diagnostic") or "")[:240],
                                      "reponse": str(e.get("reponse") or "")[:2400]} for e in essais])
            except Exception as exc:
                bilan["erreur"] = f"{type(exc).__name__}: {exc}"[:300]
            bilan.update(duree_ms=1000*(time.perf_counter()-debut), requetes=journal,
                         ecriture_ms=sum(e["ms"] for e in journal),
                         tokens_sortie=sum(e.get("tokens_sortie", 0) for e in journal))
            resultat["jeux"][jeu] = bilan
        resultat["acteur_pendant"] = acteur.bilan()
    valides = [b for b in resultat["jeux"].values() if b.get("valide")]
    resultat["controleurs_valides"] = f"{len(valides)}/{len(resultat['jeux'])}"
    resultat["ecriture_ms"] = centiles18([b["ecriture_ms"] for b in resultat["jeux"].values()])
    return resultat


def boucle19(opener, url, modele, jeux, ouvrir, ref, outils, *, cote, duree_s=BOUCLE19_S, graine=GRAINE19):
    """Synchronous one-line actor on real games: the SDK age is the grid frame of effect minus the observed frame."""
    resultat = {"cote": cote, "jeux": {}}
    tous = []
    for jeu in jeux:
        os.environ["GGA_SEED"] = str(graine)
        partie = ouvrir(jeu)
        ages, modeles_ms, refus, legales, total = [], [], 0, 0, 0
        contexte = None
        try:
            partie.initialize({"minutes": (duree_s+4)/60, "wall_s": duree_s+60})
            while not partie.is_terminal():
                obs = partie.get_observation()
                if partie.is_terminal() or obs.info.get("remaining_s") == 0 or obs.elapsed_s >= duree_s:
                    break
                largeur, hauteur = int(obs.info.get("width", 1600)), int(obs.info.get("height", 1000))
                if contexte is None:
                    contexte = contexte18({"controls": str(obs.info.get("controls", "")),
                                           "description": str(obs.info.get("description", "")),
                                           "width": largeur, "height": hauteur}, ref, outils)
                    cap, ops = ref.capacites13b(str(obs.info.get("controls", "")), str(obs.info.get("description", "")),
                                                outils(largeur, hauteur))
                if not obs.image:
                    partie.handle_tool("skip", {})
                    continue
                with Image.open(io.BytesIO(obs.image)) as source:
                    vue = rendre18(source.convert("RGB"), cote, grille=contexte["pointeur"])
                debut = time.perf_counter()
                try:
                    m = flux18(opener, url, ligne_corps19(contexte, vue, total, modele), ref, delai=10)
                    texte = m["texte"]
                except Exception:
                    texte = ""
                modeles_ms.append(1000*(time.perf_counter()-debut))
                plan = intentions19(texte, contexte)
                action = None
                if plan and plan != ["wait"]:
                    legales += 1
                    action = ref.compiler14b(plan, cap, ops, largeur, hauteur)
                elif plan == ["wait"]:
                    legales += 1
                outil, params = (action.tool, action.params) if action is not None else ("skip", {})
                recu = partie.handle_tool(outil, params)
                total += 1
                refus += recu.get("ok") is False
                if recu.get("frame") is not None and obs.frame is not None:
                    ages.append(IMAGE19_MS*(int(recu["frame"])-int(obs.frame)))
        except Exception as exc:
            resultat["jeux"][jeu] = {"erreur": f"{type(exc).__name__}: {exc}"[:300]}
            continue
        finally:
            partie.stop()
        tous += ages
        resultat["jeux"][jeu] = {"decisions": total, "refus": refus, "legales": legales/total if total else None,
                                 "age_sdk_ms": centiles18(ages), "modele_ms": centiles18(modeles_ms),
                                 "age_200ms": sum(a <= GRILLE19_MS for a in ages)/len(ages) if ages else None}
    resultat["age_sdk_ms"] = centiles18(tous)
    resultat["age_200ms"] = sum(a <= GRILLE19_MS for a in tous)/len(tous) if tous else None
    return resultat


class SGLangSonde19(SGLangSonde18):
    """Phase 18 probe engine, plus the public flags missing from the 11C launch on the witness stack."""

    def __init__(self, config, *, delai):
        super().__init__(config, delai=delai)
        self.log = self.log.with_name(f"phase19-sonde-{config['nom']}.log")
        self.jetons19 = None

    def _carte19(self):
        for motif in self.config18.get("jetons_temoin", ()):
            try:
                return self._fichier(motif, self.config18["roues"])
            except FileNotFoundError:
                continue
        return None

    def _arguments(self, venv, cible, brouillon):
        args = super()._arguments(venv, cible, brouillon)
        if not self.config18.get("temoin") or brouillon is None:
            return args
        args += list(self.config18.get("ajouter", ()))
        if (carte := self._carte19()) is not None:
            self.jetons19 = carte.name
            args += ["--speculative-token-map", str(carte)]
        self._trace("arguments19", json.dumps(args[1:], ensure_ascii=False))
        return args


def sonder19(configs, ref, outils, ouvrir, jeux, sortie, origine, *, budget_s=3600, delai_moteur=760,
             duree_boucle_s=BOUCLE19_S):
    """Capture once, then boot each engine and run the measurements its boot time allows."""
    sortie = Path(sortie)
    fichier = sortie/"phase19-sonde.json"
    etat = {"budget_s": budget_s, "cotes": list(COTES19), "seuil_ms": SEUIL19_MS, "moteurs": {}}

    def ecrire():
        fichier.write_text(json.dumps(etat, ensure_ascii=False, indent=2), encoding="utf8")

    captures, rejeux = capturer19(sortie/"phase19-captures", jeux, ouvrir, ref)
    etat.update(captures=captures, captures_s=time.monotonic()-origine,
                rejeux={j: len(r.observations) for j, r in rejeux.items()})
    ecrire()
    if len(captures) < 4:
        raise RuntimeError("Trop peu de captures réelles pour la sonde.")
    images = {}
    for fiche in captures:
        with Image.open(sortie/"phase19-captures"/fiche["fichier"]) as source:
            images[fiche["fichier"]] = source.convert("RGB")
    contextes = {}
    for fiche in captures:
        contextes.setdefault(fiche["jeu"], contexte18(fiche, ref, outils))
    opener = build_opener(ProxyHandler({}))
    for config in configs:
        nom = config["nom"]
        bilan = etat["moteurs"][nom] = {"config": config, "debut_s": time.monotonic()-origine}
        if time.monotonic()-origine > budget_s-RESERVE18-config.get("demarrage_attendu_s", 420):
            bilan["erreur"] = "budget de la sonde épuisé avant ce moteur"
            ecrire()
            continue
        serveur = SGLangSonde19(config, delai=delai_moteur)
        try:
            with Surveillance18() as suivi:
                try:
                    serveur.demarrer()
                    complet = serveur.demarrage_s <= DEMARRAGE_COMPLET19_S
                    bilan.update(demarrage_s=serveur.demarrage_s, mode=serveur.mode_actif, ram_chargement=serveur.ram13,
                                 pics_demarrage=dict(suivi.pics), carte_jetons=serveur.jetons19,
                                 mesures=list(MESURES19 if complet or config.get("temoin") else MESURES_REDUITES19))
                    ecrire()
                    url = f"http://127.0.0.1:{serveur.PORT}/v1/chat/completions"
                    modele = "phase11-qwen"
                    for i in range(3):
                        fiche = captures[i % len(captures)]
                        flux18(opener, url, ligne_corps19(contextes[fiche["jeu"]],
                               rendre18(images[fiche["fichier"]], 576), -1-i, modele), ref, delai=90)
                    bilan["ligne"] = lignes19(opener, url, modele, captures, contextes, images, ref)
                    cote = meilleure_cote19(bilan["ligne"])
                    bilan["cote_retenue"] = cote
                    ecrire()
                    bilan["ligne18"] = lignes19(opener, url, modele, captures, contextes, images, ref, cotes=(768,),
                                                passes=1)
                    ecrire()
                    if "synthese" in bilan["mesures"]:
                        bilan["synthese"] = synthese19(opener, url, modele, captures, contextes, images, ref, outils,
                                                       rejeux, cote=cote)
                        ecrire()
                    if "boucle" in bilan["mesures"]:
                        bilan["boucle"] = {str(c): boucle19(opener, url, modele, jeux, ouvrir, ref, outils, cote=c,
                                                             duree_s=duree_boucle_s)
                                           for c in dict.fromkeys((cote, 768))}
                        ecrire()
                    bilan["qualite"] = qualite18(opener, url, modele, captures, images)
                    bilan["metriques"] = metriques18(opener, serveur.PORT)
                    ecrire()
                    serveur.aide18(sortie)
                except Exception as exc:
                    bilan["erreur"] = f"{type(exc).__name__}: {exc}"[:400]
                    print(nom, bilan["erreur"], flush=True)
                bilan["pics"] = dict(suivi.pics)
        finally:
            serveur.liberer18()
            bilan["fin_s"] = time.monotonic()-origine
            ecrire()
        print(json.dumps({nom: {k: bilan.get(k) for k in ("demarrage_s", "mode", "pics", "erreur")}},
                         ensure_ascii=False), flush=True)
    etat["duree_s"] = time.monotonic()-origine
    ecrire()
    return etat
