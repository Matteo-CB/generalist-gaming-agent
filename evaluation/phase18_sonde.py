"""Phase 18 engine probe: boot, memory, streamed plan latency, concurrent coach and visual quality per engine."""
from __future__ import annotations

import base64
import io
import json
import math
import os
import random
import re
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from PIL import Image, ImageDraw, ImageFont

from outils.sglang_phase13 import PROGRES13, SGLangLocal13, memoire13, shards13


COTES18 = (576, 768, 1024)
INSTANTS18 = (1.2, 9., 22.)
GRAINE18 = 18997
ALPHABET18 = "ACDEFHJKLMNPRTUVWXY34679"
RESERVE18 = 420
NATIF18 = "mtp-natif"
POINT18 = {"type": "json_schema", "json_schema": {"name": "point", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["x", "y"],
    "properties": {"x": {"type": "integer", "minimum": 0, "maximum": 999},
                   "y": {"type": "integer", "minimum": 0, "maximum": 999}}}}}
CODE18 = {"type": "json_schema", "json_schema": {"name": "code", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["code"],
    "properties": {"code": {"type": "string", "maxLength": 8}}}}}
SCENE18 = {"type": "json_schema", "json_schema": {"name": "scene", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["state", "texts", "player"],
    "properties": {"state": {"enum": ["MENU", "PLAYING", "GAME_OVER", "SHOP"]},
                   "texts": {"type": "array", "maxItems": 12, "items": {"type": "string", "maxLength": 40}},
                   "player": {"type": "string", "maxLength": 24}}}}}
LOCALISER18 = ("You locate objects on a game screenshot. Coordinates are integers from 0 to 999, "
               "x from the left edge to the right edge and y from the top edge to the bottom edge.")
LIRE18 = "You read text on a game screenshot exactly as written."
DECRIRE18 = ("You describe a game screenshot for a player. state is the screen type, texts lists every readable "
             "word or number exactly as written, player is the avatar position as X,Y on a 0..999 grid or none.")


def centiles18(valeurs):
    """p50 and p95 by the nearest-rank rule, None on an empty series."""
    serie = sorted(v for v in valeurs if v is not None)
    if not serie:
        return {"n": 0, "p50": None, "p95": None, "max": None}
    return {"n": len(serie), "p50": serie[(len(serie)-1)//2], "p95": serie[min(len(serie)-1, math.ceil(.95*len(serie))-1)],
            "max": serie[-1]}


def geste18(tour, largeur, hauteur, rng):
    """Neutral scripted input used only to get past title screens and produce varied real frames."""
    ouverture = (("press_key", {"key": "Enter", "hold_ms": 100}), ("press_key", {"key": "Space", "hold_ms": 100}),
                 ("click", {"x": largeur//2, "y": hauteur//2}))
    if tour < 6:
        return ouverture[tour % 3]
    if rng.random() < .25:
        return "click", {"x": rng.randrange(largeur//8, 7*largeur//8), "y": rng.randrange(hauteur//8, 7*hauteur//8)}
    cle = rng.choice(("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "a", "d", "w", "s", "Space"))
    return "press_key", {"key": cle, "hold_ms": 300}


def capturer18(dossier, jeux, ouvrir, *, instants=INSTANTS18, graine=GRAINE18):
    """Save real full-size frames of each game at the given game times, with their public brief."""
    dossier.mkdir(parents=True, exist_ok=True)
    fiches = []
    for jeu in jeux:
        os.environ["GGA_SEED"] = str(graine)
        rng = random.Random(graine)
        partie = ouvrir(jeu)
        try:
            partie.initialize({"minutes": (instants[-1]+4)/60, "wall_s": instants[-1]+90})
            restants, tour = list(instants), 0
            while restants and not partie.is_terminal():
                obs = partie.get_observation()
                if partie.is_terminal() or obs.info.get("remaining_s") == 0:
                    break
                largeur, hauteur = int(obs.info.get("width", 1600)), int(obs.info.get("height", 1000))
                if obs.image and obs.elapsed_s >= restants[0]:
                    fichier = dossier/f"{jeu}-{len(instants)-len(restants)}.jpg"
                    fichier.write_bytes(obs.image)
                    fiches.append({"fichier": fichier.name, "jeu": jeu, "t_s": obs.elapsed_s, "width": largeur,
                                   "height": hauteur, "description": str(obs.info.get("description", "")),
                                   "controls": str(obs.info.get("controls", ""))})
                    restants.pop(0)
                if obs.program_left_s <= .05:
                    partie.handle_tool(*geste18(tour, largeur, hauteur, rng))
                    tour += 1
                else:
                    partie.handle_tool("skip", {})
        except Exception as exc:
            fiches.append({"jeu": jeu, "erreur": f"{type(exc).__name__}: {exc}"[:300]})
        finally:
            partie.stop()
    (dossier/"index.json").write_text(json.dumps(fiches, ensure_ascii=False, indent=2), encoding="utf8")
    return [f for f in fiches if "fichier" in f]


def rendre18(image, cote, *, grille=False, qualite=82):
    """Resize to the requested long side with Lanczos, optionally draw the 0..999 grid, and encode once."""
    largeur, hauteur = image.size
    ratio = cote/max(largeur, hauteur)
    vue = image.resize((max(1, round(largeur*ratio)), max(1, round(hauteur*ratio))), Image.Resampling.LANCZOS)
    if grille:
        w, h = vue.size
        traits = ImageDraw.Draw(vue, "RGBA")
        for repere in (*range(0, 1000, 100), 999):
            x, y = round((w-1)*repere/999), round((h-1)*repere/999)
            traits.line((x, 0, x, h-1), fill=(237, 248, 255, 51))
            traits.line((0, y, w-1, y), fill=(237, 248, 255, 51))
            traits.text((min(x+2, w-23), 2), str(repere), fill="white", stroke_width=1, stroke_fill="black")
            traits.text((2, min(y+2, h-12)), str(repere), fill="white", stroke_width=1, stroke_fill="black")
    tampon = io.BytesIO()
    vue.save(tampon, format="JPEG", quality=qualite)
    return "data:image/jpeg;base64,"+base64.b64encode(tampon.getvalue()).decode("ascii")


def police18(taille):
    for nom in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(nom, taille)
        except OSError:
            continue
    return ImageFont.load_default(size=taille)


def baliser18(image, rng):
    """Draw one ring marker and two code labels of known content on a real frame. Returns the frame and the truth."""
    image = image.copy()
    largeur, hauteur = image.size
    dessin = ImageDraw.Draw(image)
    rayon = max(6, round(.012*largeur))
    cx, cy = rng.randrange(largeur//10, 9*largeur//10), rng.randrange(hauteur//4, 3*hauteur//4)
    for marge, couleur in ((3, "black"), (1, "white"), (0, (255, 0, 255))):
        dessin.ellipse((cx-rayon-marge, cy-rayon-marge, cx+rayon+marge, cy+rayon+marge), outline=couleur,
                       width=3+marge)
    dessin.ellipse((cx-2, cy-2, cx+2, cy+2), fill=(255, 0, 255))
    verite = {"x": round(999*cx/(largeur-1)), "y": round(999*cy/(hauteur-1)), "codes": {}}
    for nom, relatif, couleur, ancre in (("petit", .015, (255, 220, 0), 0), ("moyen", .025, (0, 230, 255), 1)):
        taille = max(8, round(relatif*hauteur))
        code = "".join(rng.choice(ALPHABET18) for _ in range(5))
        police = police18(taille)
        gauche, haut, droite, bas = dessin.textbbox((0, 0), code, font=police)
        w, h = droite-gauche+12, bas-haut+12
        x = rng.randrange(largeur//20, largeur//3) if ancre == 0 else rng.randrange(2*largeur//3-w, 19*largeur//20-w)
        y = hauteur//40 if ancre == 0 else hauteur-hauteur//40-h
        dessin.rectangle((x, y, x+w, y+h), fill=(12, 14, 20), outline=couleur, width=2)
        dessin.text((x+6-gauche, y+6-haut), code, font=police, fill="white")
        verite["codes"][nom] = {"code": code, "hauteur_px": taille, "cadre": "yellow" if ancre == 0 else "cyan"}
    return image, verite


def flux18(opener, url, corps, ref, *, delai=25):
    """One streamed completion: first token, closed plan and full reply times in milliseconds."""
    debut = time.perf_counter()
    texte, premier, plan_ms, plan, fin, usage = "", None, None, None, None, {}
    requete = Request(url, data=json.dumps({**corps, "stream": True, "stream_options": {"include_usage": True}}).encode(),
                      headers={"Content-Type": "application/json"})
    with opener.open(requete, timeout=delai) as flux:
        for evenement in ref.evenements_sse14(flux):
            if evenement.get("error"):
                raise ValueError(str(evenement["error"])[:200])
            usage = evenement.get("usage") or usage
            for choix in evenement.get("choices") or ():
                fragment = (choix.get("delta") or {}).get("content") or ""
                fin = choix.get("finish_reason") or fin
                if fragment:
                    if premier is None:
                        premier = 1000*(time.perf_counter()-debut)
                    texte += fragment
                    if plan_ms is None and (plan := ref.plan_partiel14(texte)) is not None:
                        plan_ms = 1000*(time.perf_counter()-debut)
    return {"premier_token_ms": premier, "plan_ms": plan_ms, "complet_ms": 1000*(time.perf_counter()-debut),
            "texte": texte, "plan_tot": plan, "finish": fin, "tokens_prompt": int(usage.get("prompt_tokens") or 0),
            "tokens_sortie": int(usage.get("completion_tokens") or 0),
            "tokens_cache": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)}


def simple18(opener, url, corps, *, delai=40):
    debut = time.perf_counter()
    requete = Request(url, data=json.dumps(corps).encode(), headers={"Content-Type": "application/json"})
    with opener.open(requete, timeout=delai) as reponse:
        valeur = json.load(reponse)
    choix = valeur["choices"][0]
    usage = valeur.get("usage") or {}
    return {"texte": choix["message"].get("content") or "", "finish": choix.get("finish_reason"),
            "ms": 1000*(time.perf_counter()-debut), "tokens_prompt": int(usage.get("prompt_tokens") or 0),
            "tokens_cache": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)}


def contexte18(fiche, ref, outils):
    """The production actor prompt, legal grammar and plan-first schema for one captured game."""
    cap, ops = ref.capacites13b(fiche["controls"], fiche["description"], outils(fiche["width"], fiche["height"]))
    cles = ", ".join(cap.cles.values()) or "none"
    formats = {"m": "m500,500", "c": "c500,500", "r": "r500,500", "h": "h500,500", "d": "d200,500>700,500"}
    souris = ", ".join(f"{formats[k]} {v}" for k, v in ops.items()) or "none"
    commun = (f"Goal: {ref.compact_brief10(fiche['description'], 600)}\nControls: "
              f"{ref.compact_brief10(fiche['controls'], 620)}\nLegal keys: {cles}\nPointer ops (grid 0..999): {souris}")
    return {"systeme": ref.AgentSSE14.prompt_acteur13b+"\n"+commun, "coach": ref.COACH13B+"\n"+commun, "commun": commun,
            "schema": ref.schema_plan_dabord14(cap, ops), "grammaire": re.compile(ref.syntaxe13b(cap, ops)),
            "pointeur": bool(ops)}


def corps_acteur18(contexte, image, tour, modele):
    stable = "VERIFIED_CONTROLS: unknown\nPlaybook: read the scene"
    dynamique = f"IN_FLIGHT: none\nLAST: unknown\nRecent: none\nTick: {tour}"
    return {"model": modele, "temperature": 0, "max_tokens": 96, "chat_template_kwargs": {"enable_thinking": False},
            "response_format": contexte["schema"],
            "messages": [{"role": "system", "content": contexte["systeme"]},
                         {"role": "user", "content": [{"type": "text", "text": stable+"\n"+dynamique},
                                                       {"type": "image_url", "image_url": {"url": image}}]}]}


def strict18(mesure, contexte, ref):
    """A reply is strict when it ends by itself, parses as the two-field object and every intent is legal."""
    see, plan = ref.lire_plan13c(mesure["texte"], mesure["finish"])
    if mesure["finish"] != "stop" or not plan:
        return False
    return plan in (["wait"], ["continue"]) or all(
        p not in {"wait", "continue"} and contexte["grammaire"].fullmatch(p) for p in plan)


def latences18(opener, url, modele, captures, contextes, images, ref, *, passes=2, coach=None):
    """Sequential actor requests per size, grouped by game so the stable prefix repeats as it does in play."""
    resultat = {}
    for cote in COTES18:
        mesures, erreurs = [], []
        for passe in range(passes):
            for i, fiche in enumerate(captures):
                contexte = contextes[fiche["jeu"]]
                image = rendre18(images[fiche["fichier"]], cote, grille=contexte["pointeur"])
                try:
                    m = flux18(opener, url, corps_acteur18(contexte, image, 100*passe+i, modele), ref)
                    m["strict"] = strict18(m, contexte, ref)
                    m["jeu"] = fiche["jeu"]
                    mesures.append(m)
                except Exception as exc:
                    erreurs.append(f"{type(exc).__name__}: {exc}"[:160])
        prompt = sum(m["tokens_prompt"] for m in mesures)
        resultat[str(cote)] = {
            "premier_token_ms": centiles18([m["premier_token_ms"] for m in mesures]),
            "plan_ms": centiles18([m["plan_ms"] for m in mesures]),
            "complet_ms": centiles18([m["complet_ms"] for m in mesures]),
            "tokens_prompt_median": centiles18([m["tokens_prompt"] for m in mesures])["p50"],
            "tokens_sortie_median": centiles18([m["tokens_sortie"] for m in mesures])["p50"],
            "fraction_cache": sum(m["tokens_cache"] for m in mesures)/prompt if prompt else None,
            "macros_strictes": sum(m["strict"] for m in mesures)/len(mesures) if mesures else None,
            "tronquees": sum(m["finish"] == "length" for m in mesures), "erreurs": erreurs[:6],
            "gels_plus_1s": sum((m["plan_ms"] or m["complet_ms"]) > 1000 for m in mesures),
            "exemples": [m["texte"][:120] for m in mesures[:len(captures)]]}
        if coach is not None:
            resultat[str(cote)]["coach_pendant"] = coach()
    return resultat


LIGNE18 = ("Play the game on the screenshot toward the goal. Reply with ONE line and nothing else: one to three "
           "inputs separated by ';'. An input is KEY, KEY+KEY, cX,Y for a click on the 0..999 grid, or wait.")


def ligne18(opener, url, modele, captures, contextes, images, ref, *, cote=768):
    """Latency of an unconstrained one-line reply, to price the JSON schema of the plan-first format."""
    mesures, erreurs = [], []
    for i, fiche in enumerate(captures):
        contexte = contextes[fiche["jeu"]]
        image = rendre18(images[fiche["fichier"]], cote, grille=contexte["pointeur"])
        corps = corps_acteur18(contexte, image, 500+i, modele)
        corps.pop("response_format")
        corps.update(max_tokens=40, stop=["\n"])
        corps["messages"][0]["content"] = LIGNE18+"\n"+contexte["commun"]
        try:
            mesures.append(flux18(opener, url, corps, ref))
        except Exception as exc:
            erreurs.append(f"{type(exc).__name__}: {exc}"[:160])
    return {"cote": cote, "premier_token_ms": centiles18([m["premier_token_ms"] for m in mesures]),
            "complet_ms": centiles18([m["complet_ms"] for m in mesures]),
            "tokens_sortie_median": centiles18([m["tokens_sortie"] for m in mesures])["p50"],
            "exemples": [m["texte"][:80] for m in mesures[:6]], "erreurs": erreurs[:6]}


def parallele18(opener, url, modele, captures, contextes, images, ref, *, cotes=(576, 768)):
    """Actor latency while a coach request with three frames is always in flight on the same server."""
    par_jeu = {}
    for fiche in captures:
        par_jeu.setdefault(fiche["jeu"], []).append(fiche)
    arret, coach_ms, coach_erreurs = threading.Event(), [], []

    def entraineur():
        tour = 0
        while not arret.is_set():
            jeu = sorted(par_jeu)[tour % len(par_jeu)]
            vues = [{"type": "image_url", "image_url": {"url": rendre18(images[f["fichier"]], 768)}}
                    for f in par_jeu[jeu][:3]]
            corps = {"model": modele, "temperature": 0, "max_tokens": 120,
                     "chat_template_kwargs": {"enable_thinking": False},
                     "messages": [{"role": "system", "content": contextes[jeu]["coach"]},
                                  {"role": "user", "content": [{"type": "text", "text": f"Review {tour}."}, *vues]}]}
            try:
                coach_ms.append(simple18(opener, url, corps)["ms"])
            except Exception as exc:
                coach_erreurs.append(f"{type(exc).__name__}: {exc}"[:160])
                arret.wait(.5)
            tour += 1

    fil = threading.Thread(target=entraineur, daemon=True)
    fil.start()
    time.sleep(.4)
    try:
        resultat = {}
        for cote in cotes:
            mesures, erreurs = [], []
            for passe in range(2):
                for i, fiche in enumerate(captures):
                    contexte = contextes[fiche["jeu"]]
                    image = rendre18(images[fiche["fichier"]], cote, grille=contexte["pointeur"])
                    try:
                        mesures.append(flux18(opener, url, corps_acteur18(contexte, image, 900+100*passe+i, modele), ref))
                    except Exception as exc:
                        erreurs.append(f"{type(exc).__name__}: {exc}"[:160])
            resultat[str(cote)] = {"plan_ms": centiles18([m["plan_ms"] for m in mesures]),
                                   "premier_token_ms": centiles18([m["premier_token_ms"] for m in mesures]),
                                   "complet_ms": centiles18([m["complet_ms"] for m in mesures]),
                                   "gels_plus_1s": sum((m["plan_ms"] or m["complet_ms"]) > 1000 for m in mesures),
                                   "erreurs": erreurs[:6]}
    finally:
        arret.set()
        fil.join(timeout=45)
    resultat["coach_ms"] = centiles18(coach_ms)
    resultat["coach_erreurs"] = coach_erreurs[:6]
    return resultat


def qualite18(opener, url, modele, captures, images, *, graine=GRAINE18):
    """Objective localisation and small-text reading on marked real frames, plus free readings for review."""
    def demander(systeme, question, image, schema, jetons):
        corps = {"model": modele, "temperature": 0, "max_tokens": jetons, "response_format": schema,
                 "chat_template_kwargs": {"enable_thinking": False},
                 "messages": [{"role": "system", "content": systeme},
                              {"role": "user", "content": [{"type": "text", "text": question},
                                                            {"type": "image_url", "image_url": {"url": image}}]}]}
        try:
            return json.loads(simple18(opener, url, corps)["texte"])
        except Exception as exc:
            return {"erreur": f"{type(exc).__name__}: {exc}"[:120]}

    resultat = {"par_cote": {}, "lectures": []}
    for cote in COTES18:
        ecarts, lus = [], {"petit": [], "moyen": []}
        for i, fiche in enumerate(captures):
            marquee, verite = baliser18(images[fiche["fichier"]], random.Random(1000*graine+i))
            for grille in ((True, False) if cote == 768 else (True,)):
                r = demander(LOCALISER18, 'Give the centre of the magenta ring marker. Reply JSON {"x":0,"y":0}.',
                             rendre18(marquee, cote, grille=grille), POINT18, 24)
                ecart = (math.hypot(r["x"]-verite["x"], r["y"]-verite["y"])
                         if isinstance(r.get("x"), int) and isinstance(r.get("y"), int) else None)
                if grille:
                    ecarts.append(ecart)
                else:
                    resultat.setdefault("ecarts_sans_grille_768", []).append(ecart)
            vue = rendre18(marquee, cote)
            for nom, attendu in verite["codes"].items():
                r = demander(LIRE18, f'Read the five characters in the label with the {attendu["cadre"]} border. '
                             'Reply JSON {"code":"....."}.', vue, CODE18, 24)
                lus[nom].append(str(r.get("code", "")).strip().upper() == attendu["code"])
            lecture = demander(DECRIRE18, "Describe this screen.", rendre18(images[fiche["fichier"]], cote), SCENE18, 200)
            resultat["lectures"].append({"fichier": fiche["fichier"], "cote": cote, **lecture})
        valides = [e for e in ecarts if e is not None]
        resultat["par_cote"][str(cote)] = {
            "localisation_ecart": centiles18(valides), "localisation_sans_reponse": len(ecarts)-len(valides),
            "localisation_a_moins_de_25": sum(e <= 25 for e in valides)/len(ecarts) if ecarts else None,
            "texte_petit_exact": sum(lus["petit"])/len(lus["petit"]) if lus["petit"] else None,
            "texte_moyen_exact": sum(lus["moyen"])/len(lus["moyen"]) if lus["moyen"] else None}
    if "ecarts_sans_grille_768" in resultat:
        resultat["localisation_sans_grille_768"] = centiles18([e for e in resultat.pop("ecarts_sans_grille_768")
                                                               if e is not None])
    return resultat


class Surveillance18:
    """Samples the cgroup memory and the GPU memory once per second and keeps the peaks."""

    def __init__(self):
        self.pics = {"ram_current_gio": 0., "ram_anon_gio": 0., "vram_gio": 0.}
        self.arret = threading.Event()
        self.fil = threading.Thread(target=self._suivre, daemon=True)

    def _suivre(self):
        while not self.arret.wait(1.):
            m = memoire13()
            self.pics["ram_current_gio"] = max(self.pics["ram_current_gio"], m.get("memory.current", 0.))
            self.pics["ram_anon_gio"] = max(self.pics["ram_anon_gio"], m.get("anon", 0.)+m.get("shmem", 0.))
            try:
                brut = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                               text=True, timeout=5)
                self.pics["vram_gio"] = max(self.pics["vram_gio"], int(brut.splitlines()[0])/1024)
            except (OSError, ValueError, subprocess.SubprocessError):
                pass

    def __enter__(self):
        self.fil.start()
        return self

    def __exit__(self, *exc):
        self.arret.set()
        self.fil.join(timeout=4)


class SGLangSonde18(SGLangLocal13):
    """One probed engine: wheelhouse, checkpoint, drafter and flag edits come from its configuration."""

    def __init__(self, config, *, delai):
        super().__init__(delai=delai)
        self.config18 = config
        self.log = self.log.with_name(f"phase18-sonde-{config['nom']}.log")
        self.base18 = self.total18 = self.dernier18 = 0

    def _fichier(self, motif, contexte):
        return super()._fichier(motif, self.config18.get("roues", contexte) if contexte == "pennyroyal-v253" else contexte)

    def _modeles(self, mtp=True, *, cible_slug=None):
        if self.config18.get("temoin"):
            return super()._modeles(mtp, cible_slug=cible_slug)
        cible = self._dossier18(self.config18["cible"])
        # A checkpoint with its own MTP head has no drafter directory: the marker only selects the speculative flags.
        return cible, (NATIF18 if mtp and self.config18.get("arguments_mtp") else None)

    def _prechauffer(self, sources, fin):
        if self.config18.get("temoin"):
            return super()._prechauffer(sources, fin)
        # The engine's own prefetch reads this layout: only the shard list is kept, for the final cache release.
        self.shards13 = tuple(shards13(sources[0]))
        self.prefetch_fini13.set()

    def _cuda(self, venv, env):
        super()._cuda(venv, env)
        env.update(self.config18.get("env", {}))

    def _dossier18(self, parties):
        """Merge one or several mounted model directories into a single directory of symlinks."""
        sources = []
        for partie in parties:
            trouves = sorted({p.parent for p in self.montages.rglob("*.safetensors") if partie in p.parts})
            if not trouves:
                raise FileNotFoundError(partie)
            sources.append(min(trouves, key=lambda p: len(p.parts)))
        if len(sources) == 1 and (sources[0]/"model.safetensors.index.json").is_file():
            return sources[0]
        fusion = self.dossier/("fusion-"+re.sub(r"\W+", "-", parties[0]))
        fusion.mkdir(exist_ok=True)
        for source in sources:
            for fichier in source.iterdir():
                if not (fusion/fichier.name).exists():
                    (fusion/fichier.name).symlink_to(fichier, target_is_directory=fichier.is_dir())
        return fusion

    def _arguments(self, venv, cible, brouillon):
        if self.config18.get("temoin"):
            args = super()._arguments(venv, cible, brouillon)
        else:
            args = [str(venv/"bin/sglang"), "serve", "--model-path", str(cible), "--served-model-name", "phase11-qwen",
                    "--host", "127.0.0.1", "--port", str(self.PORT), *self.config18["arguments"]]
            if brouillon is not None:
                args += self.config18["arguments_mtp"]
                if jetons := self.config18.get("jetons"):
                    args += ["--speculative-token-map", str(self._fichier(jetons, self.config18["roues"]))]
            if (cible/"chat_template.jinja").is_file():
                args += ["--chat-template", str(cible/"chat_template.jinja")]
        for drapeau, valeurs in self.config18.get("remplacer", {}).items():
            if drapeau in args:
                i = args.index(drapeau)
                j = i+1
                while j < len(args) and not args[j].startswith("--"):
                    j += 1
                args[i+1:j] = valeurs
            else:
                args += [drapeau, *valeurs]
        for drapeau in self.config18.get("retirer", ()):
            if drapeau in args:
                args.remove(drapeau)
        self._trace("arguments", json.dumps(args[1:], ensure_ascii=False))
        return args

    def _lire(self, proc, phase):
        if self.config18.get("temoin"):
            return super()._lire(proc, phase)
        for ligne in proc.stdout:
            if phase == "serveur" and (m := PROGRES13.search(ligne)):
                lus, total = map(int, m.groups())
                with self.condition13:
                    if total != self.total18:
                        self.base18 += self.dernier18
                        self.total18 = total
                    self.dernier18 = lus
                    self.charge13 = max(self.charge13, self.base18+lus)
                    self.condition13.notify_all()
            self._trace(phase, ligne.rstrip())

    def aide18(self, sortie):
        """Keep the engine's own flag reference next to the measurements."""
        binaire = self.dossier/"venv/bin/sglang"
        try:
            texte = subprocess.run([str(binaire), "serve", "--help"], capture_output=True, text=True, timeout=90).stdout
            (Path(sortie)/f"phase18-sonde-{self.config18['nom']}-aide.txt").write_text(texte, encoding="utf8")
        except (OSError, subprocess.SubprocessError) as exc:
            self._trace("aide", f"indisponible: {exc}")

    def liberer18(self):
        """Stop the server, drop every checkpoint page from the cache and remove the temporary install."""
        self.arreter()
        for chemin in self.shards13:
            try:
                with chemin.open("rb", buffering=0) as f:
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        shutil.rmtree(self.dossier, ignore_errors=True)
        for _ in range(40):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", self.PORT)) != 0:
                    return
            time.sleep(.5)


def metriques18(opener, port):
    try:
        with opener.open(f"http://127.0.0.1:{port}/metrics", timeout=4) as reponse:
            lignes = reponse.read().decode(errors="replace").splitlines()
    except OSError as exc:
        return [f"indisponible: {exc}"]
    return [l for l in lignes if not l.startswith("#") and re.search(r"cache|spec|accept|queue|running", l, re.I)][:60]


def sonder18(configs, ref, outils, ouvrir, jeux, sortie, origine, *, budget_s=3000, delai_moteur=760):
    """Capture real frames once, then boot each engine in turn and run the same measurements on it."""
    sortie = Path(sortie)
    fichier = sortie/"phase18-sonde.json"
    etat = {"budget_s": budget_s, "cotes": list(COTES18), "moteurs": {}}

    def ecrire():
        fichier.write_text(json.dumps(etat, ensure_ascii=False, indent=2), encoding="utf8")

    captures = capturer18(sortie/"phase18-captures", jeux, ouvrir)
    etat["captures"] = captures
    etat["captures_s"] = time.monotonic()-origine
    ecrire()
    if len(captures) < 4:
        raise RuntimeError("Trop peu de captures réelles pour la sonde.")
    images = {}
    for fiche in captures:
        with Image.open(sortie/"phase18-captures"/fiche["fichier"]) as source:
            images[fiche["fichier"]] = source.convert("RGB")
    contextes = {}
    for fiche in captures:
        contextes.setdefault(fiche["jeu"], contexte18(fiche, ref, outils))
    opener = build_opener(ProxyHandler({}))
    for config in configs:
        nom = config["nom"]
        bilan = etat["moteurs"][nom] = {"config": config,
                                         "debut_s": time.monotonic()-origine}
        if time.monotonic()-origine > budget_s-RESERVE18-config.get("demarrage_attendu_s", 420):
            bilan["erreur"] = "budget de la sonde épuisé avant ce moteur"
            ecrire()
            continue
        serveur = SGLangSonde18(config, delai=delai_moteur)
        try:
            with Surveillance18() as suivi:
                try:
                    serveur.demarrer()
                    bilan.update(demarrage_s=serveur.demarrage_s, mode=serveur.mode_actif, ram_chargement=serveur.ram13,
                                 pics_demarrage=dict(suivi.pics))
                    ecrire()
                    url = f"http://127.0.0.1:{serveur.PORT}/v1/chat/completions"
                    modele = "phase11-qwen"
                    for i in range(3):
                        fiche = captures[i % len(captures)]
                        flux18(opener, url, corps_acteur18(contextes[fiche["jeu"]],
                               rendre18(images[fiche["fichier"]], 576), -1-i, modele), ref, delai=90)
                    bilan["latences"] = latences18(opener, url, modele, captures, contextes, images, ref)
                    ecrire()
                    if config.get("parallele"):
                        bilan["parallele"] = parallele18(opener, url, modele, captures, contextes, images, ref)
                        ecrire()
                    bilan["ligne_libre"] = ligne18(opener, url, modele, captures, contextes, images, ref)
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
