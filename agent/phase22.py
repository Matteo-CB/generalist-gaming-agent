"""Phase 22: the Phase 21 loop with eyes for movement and a memory for the whole game.

The command language, its compiler, the game area and the start step are Phase 21's, untouched. Added here:
- the actor's picture carries the last moves (what the keys move, what moves on its own, a counter that
  changed), and the keys are probed for what they do during the first seconds of play;
- a memory kept for the whole game (screens and the inputs between them, score trend, what paid, what ended a
  life, what did nothing) is cut to a few lines for the actor and handed whole to the coach;
- every menu screen met is remembered with the input that left it, and a screen taken for a menu is cleared for
  good once play is seen on it;
- a program may be cut sooner when the scene is busy, and at once when something is about to reach the avatar;
- the model server is reached without any proxy, a reply cut by the token limit loses its last command, and
  requests that keep failing are paused instead of costing every step.
Nothing here knows a game."""
from __future__ import annotations

import io
import json
import re
import threading
from time import perf_counter
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
from PIL import Image

from agent.memoire22 import Memoire22, empreinte22, signature22
from agent.perception22 import VUES22, Mouvement22, Scene22, Suivi22, analyse22, marquer22, quadriller22
from agent.phase21 import (ACTEUR21, ACTEUR_JETONS21, CANDIDAT21, COACH21, COACH_ECART21, COACH_MIN21,
                           COACH_PERIME21, COMMANDES21, COTE21, FIGE21, LETTRE21, MEME_ECRAN21, MODELE21,
                           MOTS_TOUCHES21, OUVERTURE21, PATIENCE21, PETIT21, RUPTURE21, SONDER21, SONDES21, URL21,
                           AgentPhase21, Client21, Coach21, Ecran21, candidats21, compiler21, ecrire21, lire21)
from agent.protocole import Action


ENGAGE_VIF22 = .5            # seconds of a program the next reply may not cut when the scene is busy
VIF22 = 3                    # things moving on their own that make a scene busy
DANGER22 = 1.                # seconds before a contact that make it busy too
URGENCE22 = .5               # seconds before a contact that cut the running program at once
COTE_VIF22 = 768             # long side of the actor's picture in fast play (fewer picture tokens, sooner reply)
COTE_COACH22 = 640           # long side of the coach's older pictures; its last one keeps COTE21
ANIME22 = 40                 # changed cells (of 1000) of a scene in fast play
COACH_JETONS22 = 280
ACTEUR_DELAI22 = 8.          # seconds an actor request may take before it is dropped
COACH_DELAI22 = 45.
PANNES22 = 3                 # failed requests in a row after which the model is left alone for a while
PAUSE_MAX22 = 20.            # game seconds of that pause at most
SONDAGE_S22 = 4.             # game seconds of play during which the keys the brief names are tried one by one
SONDAGE_MS22 = 250
RELACHE22 = .25              # seconds after a program's timed part during which its keys still count as held
PATIENCE_SORTIE22 = 5.       # seconds a remembered exit is replayed on its menu before the model takes over
ECRANS22 = 12                # menu screens remembered
PREUVES22 = 3                # signs of play on a screen taken for a menu that clear it for good
VIE22 = 3.                   # seconds of play before a menu coming back counts as a life lost
MORT_ECART22 = 8.            # two ends of life closer than this are one
SECOURS_S22 = 35.            # seconds without gain nor new screen before the optional sweep
SECOURS_DUREE22 = 6.
DIRECTIONS_CLAVIER22 = ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "a", "d", "w", "s")
SONDABLES22 = (*DIRECTIONS_CLAVIER22, "Space")
RISQUE22 = re.compile(r"restart|reset|pause|quit|exit|menu|give up|surrender")
CHAMP22 = re.compile(r"^\s*(STATE|SCREEN|SCORE|DIED|LEARNED|PLAN)\s*:\s*(.*)$", re.I | re.M)

_COMBO21 = "  hold w+Mouse 610 340 600; hold d+Mouse 650 330\n"
_SUIVRE21 = "- Follow the brief, the controls, and the NOTES from your coach."
COMMANDES22 = COMMANDES21.replace(_COMBO21, _COMBO21+"  move 420 560; tap 2          (point at a spot, then press "
                                  "the key that acts there: place, build, craft, use)\n")
ACTEUR22 = ACTEUR21.replace(COMMANDES21, COMMANDES22).replace(
    _SUIVRE21, "- Follow the brief, the controls and the MEMORY of this game. In it CONTROLS_VERIFIED is what each "
    "key was seen to do here (trust it over the brief), EXPLORATION is where you are and what is left to try, "
    "PROVEN is what raised the score, NEVER_DO is what failed or ended a life.\n"
    "- When the same screens keep coming back, go where EXPLORATION says you have not been.")
LEGENDE22 = ("Marks on the screenshot (not part of the game): cyan frame = what your keys move; amber frame and "
             "arrow = moving on its own, the arrow points where it is going; green line = a counter that just changed.")
COACH22 = COACH21.replace(
    "SCORE: the score, money or level shown, or ?", "SCORE: the main score or money shown, as a number alone, or ?\n"
    "DIED: what ended the last life or the game, in a few words, or none").replace(
    "for the next 30 seconds", "for the next 20 seconds").replace(
    "Reflect like a coach", "You are also given what this game taught so far: build on it, do not repeat it. "
    "Reflect like a coach")
assert COMMANDES22 != COMMANDES21 and ACTEUR22 != ACTEUR21 and "DIED" in COACH22


def touches_brief22(controles):
    """The keys the controls text names, in its order: letters, digits, arrows, Space, Enter."""
    texte = controles or ""
    bas = texte.lower()
    touches = []
    if re.search(r"\bwasd\b|\bw\s*[/,]?\s*a\s*[/,]?\s*s\s*[/,]?\s*d\b", bas):
        touches += ["w", "a", "s", "d"]
    if "arrow" in bas or re.search("[←→↑↓]", texte):
        nommees = [n for mot, n in (("left", "ArrowLeft"), ("right", "ArrowRight"), ("up", "ArrowUp"),
                                    ("down", "ArrowDown")) if re.search(rf"\b{mot}\b", bas)]
        touches += nommees if len(nommees) >= 2 else ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"]
    touches += [n for mot, n in MOTS_TOUCHES21.items() if re.search(rf"\b{mot}\b", bas)]
    for a, b in re.findall(r"(?<![\w.])(\d)\s*(?:-|–|to)\s*(\d)(?![\w.])", bas):
        touches += [str(k) for k in range(int(a), int(b)+1)]
    touches += re.findall(r"(?<![\w.,])(\d)(?![\w.,%])", texte)
    touches += [l.lower() for l in LETTRE21.findall(texte)
                if l not in "AI" or re.search(rf"\b(press|key)\s+{l}\b", texte)]
    return list(dict.fromkeys(touches))[:14]


def risquees22(controles):
    """The keys the controls text ties to restarting, pausing or leaving: never tried blindly."""
    touches = []
    for phrase in re.split(r"(?<=[.;])\s+", controles or ""):
        if RISQUE22.search(phrase.lower()):
            touches += touches_brief22(phrase)
    return set(touches)


def tenues22(ops):
    """The keys a program held, when it held one set of keys and nothing else: () for none, None when the
    program mixed inputs and no effect can be credited to a key."""
    ensembles = {frozenset(o.touches) for o in ops or () if o.touches}
    souris = any(o.nom in ("clic", "clics", "glisser", "molette") or o.boutons for o in ops or ())
    if not ensembles:
        return None if souris else ()
    if len(ensembles) > 1 or souris:
        return None
    return tuple(sorted(next(iter(ensembles))))


class Client22(Client21):
    """The local model server, reached directly whatever proxy the notebook's environment names."""

    def __init__(self, url=URL21, modele=MODELE21, ouvrir=None):
        super().__init__(url, modele, ouvrir or build_opener(ProxyHandler({})).open)

    def demander22(self, systeme, images, texte, jetons, *, ligne, temperature=0.):
        """(reply, whether the token limit cut it)."""
        corps = {"model": self.modele, "max_tokens": int(jetons), "temperature": float(temperature),
                 "top_p": .9 if temperature > 0 else 1., "top_k": 20 if temperature > 0 else 1,
                 "chat_template_kwargs": {"enable_thinking": False}, "skip_special_tokens": True,
                 "messages": [{"role": "system", "content": systeme},
                              {"role": "user", "content": [*map(self._image, images), {"type": "text", "text": texte}]}]}
        if ligne:
            corps["stop"] = ["\n"]
        requete = Request(self.url, data=json.dumps(corps).encode(), headers={"Content-Type": "application/json"})
        with self.ouvrir(requete, timeout=ACTEUR_DELAI22 if ligne else COACH_DELAI22) as reponse:
            choix = json.loads(reponse.read())["choices"][0]
        message = choix.get("message") or {}
        texte = (message.get("content") or message.get("reasoning_content") or "").strip()
        return re.sub(r"(?s)<think>.*?</think>", "", texte).strip(), choix.get("finish_reason") == "length"

    def demander(self, systeme, images, texte, jetons, *, ligne, temperature=0.):
        return self.demander22(systeme, images, texte, jetons, ligne=ligne, temperature=temperature)[0]


class Coach22(Coach21):
    def lancer(self, partie, t, systeme, images, texte):
        boite = {"partie": partie, "t": t, "texte": "", "erreur": None, "ms": None}

        def travail():
            debut = perf_counter()
            try:
                boite["texte"] = self.client.demander(systeme, images, texte, COACH_JETONS22, ligne=False)
            except Exception as erreur:
                boite["erreur"] = f"{type(erreur).__name__}: {erreur}"[:160]
            boite["ms"] = (perf_counter()-debut)*1000

        self.boite, self.fil = boite, threading.Thread(target=travail, daemon=True)
        self.fil.start()


class AgentPhase22(AgentPhase21):
    """`marques`: the last moves drawn on the actor's picture. `sondage`: the brief's keys tried one by one when
    play starts. `carte`: the map of screens. `secours_code`: a scripted sweep when nothing has paid nor opened
    for SECOURS_S22 seconds. Each can be switched off to measure what it brings."""

    def __init__(self, client=None, *, marques=True, sondage=True, carte=True, secours_code=False):
        self.marques, self.sondage, self.avec_carte, self.secours_code = marques, sondage, carte, secours_code
        super().__init__(client or Client22())
        self.coach = Coach22(self.client)
        for nom in ("sondages22", "menus22", "morts22", "disjoncteur22", "coupes22", "secours22", "vues_vives22",
                    "urgences22", "sorties_rejouees22"):
            self.statistiques.setdefault(nom, 0)

    def _nouvelle(self):
        super()._nouvelle()
        self.mouvement, self.suivi, self.memoire, self.scene = Mouvement22(), Suivi22(), Memoire22(), Scene22()
        self.ecrans = []                          # {"ecran", "sortie": (ops, game area) or None, "refute", "genre"}
        self.menu, self.menu_t, self.preuves, self.dernier_choix = None, 0., 0, None
        self.ecran_vu = self.ecran_coach = None
        self.plan, self.etat_coach = "", ""
        self.jeu_t = None                         # game time when play began
        self.touches_brief, self.directions, self.sondes_touches = [], [], []
        self.bouge_fenetre, self.zone_vue, self.cle_vue = False, None, None
        self.engage_debut = -1.
        self.rupture_t, self.mort_t, self.autopsie = -10., -10., None
        self.pannes, self.pause_modele = 0, -1.
        self.secours_t, self.secours_i = None, 0

    # ---- one decision ----
    def step(self, obs, tools):
        try:
            action = self._decider(obs)
        except Exception as erreur:
            self.erreurs_vlm = (self.erreurs_vlm+[f"{type(erreur).__name__}: {erreur}"[:160]])[-12:]
            action = Action("skip", {}, {"phase22": "erreur"})
        self.statistiques["decisions"] += 1
        return action

    def _decider(self, obs):
        t = float(getattr(obs, "elapsed_s", 0.) or 0.)
        info = getattr(obs, "info", None) or {}
        retour = getattr(obs, "last_action", None) or {}
        brief = str(info.get("description", ""))
        relance = any(d.get("code") in ("reload", "relaunch") for d in retour.get("dropped") or ())
        if (relance or t < self.dernier_t-.5 or (t == self.dernier_t and not retour and self.pas)
                or (self.brief is not None and brief != self.brief)):
            self._nouvelle()
        self.brief, self.dernier_t = brief, t
        image = Image.open(io.BytesIO(obs.image)).convert("RGB")
        largeur, hauteur = int(info.get("width") or image.size[0]), int(info.get("height") or image.size[1])
        if not self.pas:
            controles = str(info.get("controls", ""))
            self.candidats = candidats21(controles)
            self.touches_brief = touches_brief22(controles)
            self.directions = [k for k in self.touches_brief if k in DIRECTIONS_CLAVIER22]
            risquees = risquees22(controles)
            self.sondes_touches = [k for k in self.touches_brief if k in SONDABLES22 and k not in risquees]

        # movement is read on the game area, not on the page around it; when that area grows the two frames
        # are not of the same place and nothing is concluded from them
        self.cadre.voir(image, largeur, hauteur)
        petit = analyse22(image.crop(self.cadre.image) if self.cadre.image else image)
        if self.cadre.image != self.zone_vue and self.pas:
            self.mouvement.avant, scene = petit, Scene22(delta=0.)
        else:
            scene = self.mouvement.voir(petit)
        self.zone_vue, self.scene = self.cadre.image, scene
        delta = scene.delta
        # what changed over the interval that just ended belongs to the program that ran in it
        tourne = self.en_cours
        tenues = tenues22(tourne["prog"]) if tourne is not None else ()
        if tenues and not tourne["ouvert"] and t > self.engage_debut+tourne["engage"]+RELACHE22:
            tenues = ()                           # its keys were released: what happens now is not their doing
        self.suivi.voir(scene, tenues, t)
        if tourne is not None and self.pas:
            tourne["change"] = max(tourne["change"] or 0., delta)
            tourne["actif"] = max(tourne["actif"], 1. if scene.bouge else 0.)
            if scene.compteur and tourne["ops"] and self.menu is None:   # a menu's buttons are not counters
                self.memoire.compteur(t, tourne["ops"], tourne["sig"])
        if self.suivant is not None:
            self._clore(self.en_cours)
            self.en_cours, self.suivant = self.suivant, None
            self.latence = min(1.5, max(.2, .7*self.latence+.3*(t-self.en_cours["t"])))
            self.engage_debut, self.engage_fin = t, t+self.en_cours["engage"]
        self.bouge_fenetre = self.bouge_fenetre or scene.bouge
        if delta > RUPTURE21 and self.pas:
            self.rupture_t = t
        cle = 0
        if self.avec_carte:
            cle = self.memoire.carte.voir(empreinte22(Image.fromarray(petit.astype(np.uint8))), t,
                                          tourne["sig"] if tourne is not None else "")["id"]
            if cle != self.cle_vue:
                self.suivi.ecran()                # "this key does nothing" was true of the screen left behind
            self.cle_vue = cle
        refus = self._refus(retour)
        if isinstance(retour.get("wall_latency_s"), (int, float)):
            self.ages_application_ms.append(retour["wall_latency_s"]*1000)
        self.images.append((t, obs.image))
        self.pas += 1
        self.ecran_vu = Ecran21(image)
        self._conseiller22(info, t, delta, refus, cle)

        depart = self._menus(t)
        if depart is not None:
            return self._hors_journal22(depart, largeur, hauteur)
        if self.jeu_t is None:
            self.jeu_t = t
        # the timed part of the running program goes to its end; sooner when the scene is busy, and not at all
        # when something is about to reach the avatar
        contact = self.suivi.contact(t)
        vif = len(self.suivi.mobiles(t)) >= VIF22 or (contact is not None and contact < DANGER22)
        urgent = contact is not None and contact < URGENCE22
        fin = min(self.engage_fin, self.engage_debut+ENGAGE_VIF22) if vif else self.engage_fin
        if self.en_cours is not None and t+self.latence < fin-.05 and delta <= RUPTURE21 and not refus:
            if not urgent:
                self.statistiques["engages21"] += 1
                return Action("skip", {}, {"phase22": "engage"})
            self.statistiques["urgences22"] += 1

        self.fige = self.fige+1 if not self.bouge_fenetre else 0
        self.bouge_fenetre = False
        sonde, secours = self._sonder(t), self._secours(t)
        if sonde:
            mode, texte = "sondage", sonde
        elif secours:
            mode, texte = "secours", secours
        elif self.fige >= SONDER21 and self.fige % 2 == 0:
            mode, texte = "sonde", SONDES21[self.sonde % len(SONDES21)]
            self.sonde += 1
            self.statistiques["sondes21"] += 1
        elif t < self.pause_modele:
            mode, texte = "repete", ecrire21(self._dernier_bon())
        else:
            mode, texte = "acteur", self._acteur22(image, info, t, refus, cle, vif)
        ops = lire21(texte)
        if mode == "acteur":
            if ops:
                self.statistiques["macros_strictes"] += 1
                self.reponses_valides = (self.reponses_valides+[texte[:120]])[-12:]
            else:
                self.statistiques["vides21"] += 1
                self.reponses_invalides = (self.reponses_invalides+[texte[:120]])[-12:]
                if self.fige < 3:                 # no dead turn: what moved the screen last plays again
                    ops, mode = self._dernier_bon(), "repete"
                    self.statistiques["repetes21"] += bool(ops)
        return self._envoyer(ops, mode, largeur, hauteur, t, cle)

    def _envoyer(self, ops, mode, largeur, hauteur, t, cle):
        action, engage, self.pointeur = compiler21(ops, largeur, hauteur, self.pointeur, self.cadre.ecran,
                                                   self.sequence)
        self.dernier_outil = action.tool
        cmd, sig = ecrire21(ops) or "skip", signature22(ops)
        entree = {"t": t, "cmd": cmd, "change": None, "actif": 0., "cle": cle if ops else None,
                  "ops": ops if mode in ("acteur", "repete") and ops else None, "prog": ops, "sig": sig,
                  "engage": engage, "mode": mode, "cadre": self.cadre.ecran,
                  "ouvert": bool(ops) and ops[-1].nom == "tenir" and ops[-1].ms is None}
        self.journal.append(entree)
        self.suivant = entree
        self.memoire.carte.essayer(sig)
        if mode == "acteur":
            self.memoire.exemple(sig, ops)
        action.meta["phase22"] = f"{mode}: {cmd}"[:200]
        return action

    def _hors_journal22(self, choix, largeur, hauteur):
        ops, cadre = choix or ([], None)
        if not ops:
            return Action("skip", {}, {"phase22": "depart"})
        action, _, self.pointeur = compiler21(ops, largeur, hauteur, self.pointeur, cadre, self.sequence)
        self.dernier_outil = action.tool
        action.meta["phase22"] = f"depart: {ecrire21(ops)}"[:200]
        return action

    def _clore(self, entree):
        """A program was replaced: if nothing but a timer changed while it ran, it did nothing on that screen."""
        if entree is not None and entree["cle"] is not None and entree["change"] is not None and entree["actif"] < FIGE21:
            self.memoire.inutile(entree["cle"], entree["cmd"])

    # ---- menus ----
    def _connu(self, ecran, refutes=False):
        """Index of the remembered menu screen this frame shows, or None."""
        meilleur, part = None, MEME_ECRAN21
        for i, connu in enumerate(self.ecrans):
            if connu["refute"] is refutes and ecran.montre(connu["ecran"]) >= part:
                meilleur, part = i, ecran.montre(connu["ecran"])
        return meilleur

    def _menus(self, t):
        """On a remembered menu screen: (program, its game area) to play, [] to let the last one take effect;
        None when the model plays."""
        ecran = self.ecran_vu
        if not self.ecrans and t <= OUVERTURE21 and ecran.lisible():
            self.ecrans.append({"ecran": ecran, "sortie": None, "refute": False, "genre": "menu", "ouverture": True})
        ici = self._connu(ecran)
        if self.menu is not None and ici != self.menu:                  # the screen was left
            self.statistiques["sorties_depart21"] += 1
            quitte = self.ecrans[self.menu]
            if not self.modele_joue and self.dernier_choix:
                quitte["sortie"] = self.dernier_choix
            elif self.modele_joue:
                joues = [e for e in self.journal if e["mode"] == "acteur" and e["prog"] and e["t"] <= t-self.latence+.15]
                if joues:
                    quitte["sortie"] = (joues[-1]["prog"], joues[-1]["cadre"])
        if ici is not None and ici != self.menu:                        # a menu screen comes up
            self.menu_t, self.candidat_i, self.modele_joue, self.preuves, self.dernier_choix = t, 0, False, 0, None
            self.statistiques["menus22"] += 1
            if self.jeu_t is not None and t-max(self.jeu_t, self.mort_t) >= VIE22 and self.menu is None:
                self._fin_de_vie(t)
        self.menu = ici
        if ici is None:
            self.etat_semantique = "PLAYING"
            return None
        connu = self.ecrans[ici]
        # play seen on what code took for a menu: the avatar answering the keys, a counter going up
        if (self.suivi.avatar is not None and self.suivi.avatar["t"] == t) or self.scene.compteur:
            self.preuves += 1
            if self.preuves >= PREUVES22:
                self._refuter()
                return None
        scripts = connu["ouverture"] or connu["sortie"] is not None
        patience = PATIENCE21 if connu["ouverture"] else PATIENCE_SORTIE22
        if not self.modele_joue and (not scripts or t-self.menu_t >= patience):
            self.modele_joue = True               # not a menu these inputs leave: the model reads its buttons
        if self.modele_joue:
            self.etat_semantique = "PLAYING"
            return None
        self.etat_semantique = "MENU"
        self.statistiques["depart21"] += 1
        if self.pas % CANDIDAT21:
            return []
        ordre = ([connu["sortie"]] if connu["sortie"] else [])+[(lire21(c), None) for c in self.candidats]
        self.dernier_choix = ordre[self.candidat_i % len(ordre)]
        self.statistiques["sorties_rejouees22"] += bool(connu["sortie"]) and self.candidat_i % len(ordre) == 0
        self.candidat_i += 1
        return self.dernier_choix

    def _refuter(self):
        if self.menu is not None:
            self.ecrans[self.menu]["refute"] = True
            self.menu, self.modele_joue = None, True
            self.etat_semantique = "PLAYING"

    def _fin_de_vie(self, t, cause=""):
        if t-self.mort_t >= MORT_ECART22:
            self.statistiques["morts22"] += 1
            self.mort_t = t
            self.memoire.mort(t)
            if not cause:
                self.autopsie = t                 # the coach is asked what the last frames show
        if cause:
            self.memoire.cause(t, cause)

    # ---- scripted turns ----
    def _sonder(self, t):
        """During the first seconds of play, short holds of each key the brief names until it was seen enough."""
        if not self.sondage or self.jeu_t is None or t-self.jeu_t > SONDAGE_S22 or self.menu is not None:
            return ""
        restantes = [k for k in self.sondes_touches if self.suivi.effets.get(k, (0, 0, 0))[2] < VUES22]
        if not restantes:
            return ""
        self.statistiques["sondages22"] += 1
        return f"hold {restantes[0]} {SONDAGE_MS22}"

    def _secours(self, t):
        """Optional last resort: nothing paid and no new screen for SECOURS_S22 seconds -> a few seconds of
        inputs not tried on this screen. Never while the score rises."""
        if not self.secours_code or self.jeu_t is None:
            return ""
        if self.secours_t is not None and t-self.secours_t < SECOURS_DUREE22:
            pass
        elif t-max(self.jeu_t, self.memoire.hausse_t or 0., self.memoire.carte.nouveau_t or 0.,
                   (self.secours_t or -SECOURS_S22)+SECOURS_DUREE22) >= SECOURS_S22:
            self.secours_t = t
        else:
            return ""
        essais = self.memoire.carte.ici["essais"] if self.memoire.carte.ici else {}
        balayage = [f"hold {d} 600" for d in self.directions if not any(d in s.split("+") for s in essais)]
        balayage += ["tap Space", "tap Enter"]+[f"click {x} {y}" for y in (170, 500, 830) for x in (170, 500, 830)]
        self.secours_i += 1
        self.statistiques["secours22"] += 1
        return balayage[(self.secours_i-1) % len(balayage)]

    # ---- the prompts ----
    def _vue(self, image, cote, marques=False, t=0.):
        """What the model sees: the game area, enlarged when small, the last moves, the grid on top."""
        vue = image.crop(self.cadre.image) if self.cadre.image else image.copy()
        zone, cote_vue = vue.size, max(vue.size)
        if cote_vue < PETIT21:
            k = min(3, -(-PETIT21//cote_vue))
            vue = vue.resize((vue.size[0]*k, vue.size[1]*k), Image.NEAREST)
        vue.thumbnail((cote, cote))
        if marques:
            vue = marquer22(vue, None, zone, self.suivi, self.scene, t)
        return quadriller22(vue)

    def _demander(self, *arguments, **options):
        precis = getattr(self.client, "demander22", None)
        if precis is not None:
            return precis(*arguments, **options)
        return self.client.demander(*arguments, **options), False

    def _acteur22(self, image, info, t, refus, cle, vif):
        etat = "menu" if self.menu is not None else self.etat_coach or "playing"
        directions = self.directions or [k for k in self.suivi.effets if k in DIRECTIONS_CLAVIER22]
        texte = [self._brief(info)]
        if self.touches_brief:
            texte.append("Keys this game names: "+" ".join(self.touches_brief))
        texte += [self._temps(info, t), "MEMORY of this game:\n"+self.memoire.briefing(
            t, etat, self.suivi.controles(), directions, self.plan, ecrire21)]
        texte.append("Recent inputs (oldest first):\n"+self._journal(4))
        alertes = self._alertes(refus, cle)
        if alertes:
            texte.append("WARNING: "+alertes)
        calme = self.fige >= 1 or self.menu is not None or t-self.rupture_t < 2. or etat != "playing"
        anime = vif or self.scene.camera or self.scene.cases >= ANIME22
        cote = COTE_VIF22 if anime and not calme else COTE21
        self.statistiques["vues_vives22"] += cote == COTE_VIF22
        if self.marques:
            texte.append(LEGENDE22)
        texte.append("The screenshot is NOW. Your commands:")
        debut = perf_counter()
        try:
            reponse, coupe = self._demander(ACTEUR22, [self._vue(image, cote, self.marques, t)], "\n".join(texte),
                                            ACTEUR_JETONS21, ligne=True,
                                            temperature=.35 if self.fige >= 2 or self._boucle() else 0.)
        except Exception as erreur:
            self.statistiques["erreurs_inference"] += 1
            self.erreurs_vlm = (self.erreurs_vlm+[f"{type(erreur).__name__}: {erreur}"[:160]])[-12:]
            self.pannes += 1
            if self.pannes >= PANNES22:           # the server is down or stuck: stop paying for it at every step
                self.pause_modele = t+min(PAUSE_MAX22, 2.**(self.pannes-PANNES22+1))
                self.statistiques["disjoncteur22"] += 1
            return ""
        finally:
            self.latences_inference_ms.append((perf_counter()-debut)*1000)
        self.pannes = 0
        self.statistiques["reponses"] += 1
        if coupe and ";" in reponse:              # the limit fell inside the last command: it is not played
            reponse = reponse.rsplit(";", 1)[0]
            self.statistiques["coupes22"] += 1
        return reponse

    def _conseiller22(self, info, t, delta, refus, cle):
        boite = self.coach.recevoir()
        if boite is not None:
            self.latences_coach_ms.append(boite["ms"])
            if boite["erreur"]:
                self.statistiques["coach_erreurs"] += 1
                self.erreurs_vlm = (self.erreurs_vlm+["coach "+boite["erreur"]])[-12:]
            elif boite["partie"] != self.partie or t-boite["t"] > COACH_PERIME21:
                self.statistiques["conseils_perimes"] += 1
            else:
                self.statistiques["coach_reponses"] += 1
                self._noter22(boite["texte"], t, boite["t"], cle)
        depuis = None if self.coach_t is None else t-self.coach_t
        if not (depuis is None or depuis >= COACH_ECART21 or (self.autopsie is not None and depuis >= 2.)
                or (depuis >= COACH_MIN21 and (self.fige >= 3 or delta > RUPTURE21 or self._boucle()))):
            return
        if not self.coach.libre(self.partie):
            return
        fin, self.autopsie = self.autopsie, None
        vues = self._vues_coach22(t, fin)
        texte = [self._brief(info), self._temps(info, t)]
        resume = self.memoire.resume(t, ecrire21)
        if resume:
            texte.append("What this game taught so far:\n"+resume)
        if self.plan:
            texte.append("Your previous plan: "+self.plan)
        if self.suivi.controles():
            texte.append("Keys seen to act: "+self.suivi.controles())
        texte.append("Recent inputs (oldest first):\n"+self._journal(8))
        alertes = self._alertes(refus, cle)
        if alertes:
            texte.append("WARNING: "+alertes)
        ages = ", ".join(f"{t-quand:.1f} s ago" for quand, _ in vues[:-1])
        texte.append(f"Screenshots: {ages+', ' if ages else ''}and NOW (last).")
        if fin is not None:
            texte.append("A life or the game just ended: the older screenshots are its last moments. Say in DIED "
                         "what ended it and in PLAN how to avoid it.")
        self.coach.lancer(self.partie, t, COACH22, [vue for _, vue in vues], "\n".join(texte))
        self.coach_t, self.ecran_coach = t, (self.ecran_vu, cle)

    def _vues_coach22(self, t, fin=None):
        """Two older frames, small, and the frame of now at full size, all cut to the current game area. After a
        life ended the older ones are its last moments."""
        images = list(self.images)
        ages = (8., 3.) if fin is None else (t-fin+1.6, t-fin+.8, t-fin+.2)
        choisies = []
        for age in ages:
            avant = [i for i in images[:-1] if i[0] <= t-age+(.6 if fin is None else .12)]
            if avant and all(avant[-1][0] != c[0] for c in choisies):
                choisies.append(avant[-1])

        def ouvrir(jpeg):
            return Image.open(io.BytesIO(jpeg)).convert("RGB")

        return ([(quand, self._vue(ouvrir(jpeg), COTE_COACH22)) for quand, jpeg in choisies]
                + [(images[-1][0], self._vue(ouvrir(images[-1][1]), COTE21))])

    def _noter22(self, texte, t, quand, cle):
        champs = {nom.upper(): valeur.strip() for nom, valeur in CHAMP22.findall(texte)}
        if champs.get("PLAN"):
            self.plan = champs["PLAN"][:190]
        self.memoire.apprendre(champs.get("LEARNED", ""))
        notes = [f"{nom}: {champs[nom][:190]}" for nom in ("SCREEN", "LEARNED", "PLAN") if champs.get(nom)]
        if notes:
            self.notes = "\n".join(notes)
            self.statistiques["coach_appliques"] += 1
        score = champs.get("SCORE", "")
        if score and score != "?":
            self.lectures.append((quand, score[:24]))
            self.memoire.lecture(quand, score, [e["sig"] for e in self.journal if e["sig"] and e["mode"] == "acteur"])
        etat = champs.get("STATE", "").lower()
        self.etat_coach = next((nom for nom in ("playing", "menu", "over") if etat.startswith(nom)), self.etat_coach)
        if etat.startswith("playing"):
            self._refuter()                       # the coach saw play on what code took for a menu
        elif etat.startswith(("menu", "over")) and self.ecran_coach is not None:
            ecran, alors = self.ecran_coach
            if alors == cle and ecran.lisible() and self._connu(ecran) is None and self._connu(ecran, True) is None \
                    and len(self.ecrans) < ECRANS22 and self.scene.delta <= RUPTURE21:
                self.ecrans.append({"ecran": ecran, "sortie": None, "refute": False, "ouverture": False,
                                    "genre": "over" if etat.startswith("over") else "menu"})
        cause = champs.get("DIED", "")
        if etat.startswith("over") or (cause and cause.lower().strip(" .") not in ("none", "no", "?", "n/a")):
            if self.jeu_t is not None:
                self._fin_de_vie(quand, cause)

    def bilan22(self, t=None):
        t = self.dernier_t if t is None else t
        return {**self.bilan21(), "controles": self.suivi.controles(), "ecrans": len(self.memoire.carte.noeuds),
                "menus": [(e["genre"], e["refute"], bool(e["sortie"])) for e in self.ecrans],
                "tendance": self.memoire.tendance(t), "morts": dict(self.memoire.morts),
                "gains": dict(self.memoire.gains.most_common(4)),
                "compteurs": dict(self.memoire.compteurs.most_common(4)), "plan": self.plan}
