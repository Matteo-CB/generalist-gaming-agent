"""Image-and-brief agent with bounded decisions and episode-local evidence."""

from dataclasses import replace
import io
import re
from statistics import median
from time import perf_counter

from PIL import Image, ImageDraw

from agent.memoire22 import Carte22, Memoire22, commande_test22, ressemblance22
from agent.perception22 import Suivi22, direction22, viseur22
from agent.phase21 import COTE21, FIGE21, VERBES21, ecrire21, lire21
from agent.phase22 import (
    ACTEUR22, COTE_VIF22, COACH_INCREMENTAL22, DIRECTIONS_CLAVIER22, INTERDITES_TEST22,
    PANNES22, PAUSE_MAX22, POINTEUR_TEST22, VIDE_CHAMP22,
    AgentPhase22, Client22, Coach22, normaliser_test22,
)


CHAMPS23 = re.compile(
    r"^(?:STATE|SCREEN|SCORE|DIED|PROVEN(?:_CONTROLS)?|NEVER_DO|PLAN|RULES|BEST_STRAT|"
    r"BEST_LIFE|TEST|EXPLORATION|SCORING|MECHANIC|LEARNED|WHY|THINK)\s*:", re.I
)
CMD23 = re.compile(r"^(?:CMD|COMMANDS?|ACTION)[ \t]*:[ \t]*", re.I)
SCORING23 = re.compile(r"^[ \t]*SCORING[ \t]*:[ \t]*(.*)$", re.I | re.M)
ACTEUR23 = ACTEUR22.replace(
    "Reply with ONE line of commands and nothing else.",
    "Use the short output format in the current request. Never echo playbook headings."
)
COACH23 = COACH_INCREMENTAL22.replace("At most 1000 ms", "At most 800 ms").replace(
    "One line per field:", "Explain which visible action actually increases the main score. "
    "One line per field: SCORING: verified scoring trigger or none;"
)
CADENCE_HYBRIDE23 = (
    "FAST HYBRID: move and aim or fire together when the controls allow it. "
    "Use one simultaneous hold, or a short move/aim then action. Avoid opposite moves in one reply."
)
CADENCE_CLAVIER23 = "FAST KEYS: use one decisive move or key combo (150-350 ms), without reversing in this reply."


def _cout23(op):
    if op.nom == "appui":
        return 150 * op.n
    if op.nom == "clics":
        return 100 * op.n
    if op.nom == "clic":
        return 150
    if op.nom == "glisser":
        return 800
    return max(50, round((op.ms or 50) / 50) * 50)


def borner23(ops, *, calme=False, limite_ms=900):
    if not calme:
        return ops
    retenues, pas, restant = [], 3, limite_ms
    for op in ops:
        if not pas or restant < 50:
            break
        if op.nom in ("appui", "clics"):
            n = min(op.n, pas, restant // (150 if op.nom == "appui" else 100))
            if not n:
                break
            op = replace(op, n=n)
        elif op.nom in ("tenir", "viser", "attendre"):
            op = replace(op, ms=min(op.ms if op.ms is not None else 250, restant // 50 * 50))
        cout = _cout23(op)
        if cout > restant:
            break
        retenues.append(op)
        restant -= cout
        pas -= op.n if op.nom in ("appui", "clics") else 1
    return retenues


def _pointeur23(op):
    return op.nom in POINTEUR_TEST22 or bool(op.boutons) or op.xy is not None


def lire23(texte, *, avec_souris, calme=False, coupe=False):
    """Parse only the DSL, discard playbook echoes and cap the expanded program."""
    lignes = texte.splitlines()
    if coupe and lignes and not texte.endswith("\n"):
        lignes.pop()
    explicites, directes = [], []
    for ligne in lignes:
        ligne = ligne.strip().lstrip("-* ").strip(chr(96)).strip()
        if not ligne or CHAMPS23.match(ligne):
            continue
        marque = CMD23.match(ligne)
        contenu = CMD23.sub("", ligne)
        ops = []
        for morceau in re.split(r"[;|]", contenu):
            morceau = morceau.strip()
            if CHAMPS23.match(morceau):
                break
            if not morceau or morceau.split()[0].lower().rstrip(":") not in VERBES21:
                break
            lu = lire21(morceau)
            if not lu or any(op.nom == "ecrire" or (not avec_souris and _pointeur23(op)) for op in lu):
                break
            ops.extend(lu)
        if ops:
            (explicites if marque else directes).append(ops[:12])
    ops = explicites[-1] if explicites else directes[0] if directes else []
    return borner23(ops, calme=calme)


def grille23(vue):
    """Fine low-contrast 0–999 guides on the pointer's actual coordinate space."""
    largeur, hauteur = vue.size
    dessin = ImageDraw.Draw(vue, "RGBA")
    for valeur in range(100, 1000, 100):
        x, y = round(valeur*(largeur-1)/999), round(valeur*(hauteur-1)/999)
        dessin.line((x, 0, x, hauteur-1), fill=(215, 222, 230, 34))
        dessin.line((0, y, largeur-1, y), fill=(215, 222, 230, 34))
        dessin.text((x+1, 0), str(valeur), fill=(245, 245, 245, 220), stroke_width=1,
                    stroke_fill=(10, 10, 10, 215))
        dessin.text((1, y+1), str(valeur), fill=(245, 245, 245, 220), stroke_width=1,
                    stroke_fill=(10, 10, 10, 215))
    return vue


class Suivi23(Suivi22):
    def controles(self):
        sens = self._sens(self.avatar) if self.avatar is not None else {}
        return ", ".join(f"{k}->{direction22(dx, dy)}" for k, (dx, dy, n) in
                         sorted(sens.items(), key=lambda item: -item[1][2])[:8])


class Carte23(Carte22):
    """Confirm a room change with a second view before crediting its exit."""

    def __init__(self, scene, actif):
        super().__init__()
        self.scene, self.actif = scene, actif
        self.candidat = None
        self.confirmes = set()

    def voir(self, empreinte, t, signature=""):
        if self.ici is None:
            return super().voir(empreinte, t)
        scene = self.scene()
        if scene.camera:
            self.candidat = None
            self.naissances = []
        elif self.actif() and ressemblance22(self.ici["print"], empreinte) < .83:
            if self.candidat and ressemblance22(self.candidat[0], empreinte) >= .88:
                if t-self.candidat[1] >= .35:
                    avant = self.ici["id"]
                    noeud = super().voir(empreinte, t, self.candidat[2])
                    self.confirmes.add((avant, noeud["id"]))
                    self.candidat = None
                    return noeud
            elif signature and scene.delta >= .10:
                self.candidat = (empreinte, t, signature[:48])
            else:
                self.candidat = None
        else:
            self.candidat = None
        return self.ici

    def essayer(self, signature):
        if self.ici and len(self.ici["essais"]) >= 48 and signature not in self.ici["essais"]:
            return
        super().essayer(signature)

    def defile(self, t):
        return self.scene().camera or super().defile(t)

    def exploration(self, t, directions=()):
        if not self.confirmes or not self.actif():
            return ""
        if len(self.confirmes) > 48:
            ids = {n["id"] for n in self.noeuds}
            self.confirmes = {(a, b) for a, b in self.confirmes if a in ids and b in ids}
        return super().exploration(t, directions)


class Memoire23(Memoire22):
    def __init__(self, scene, actif):
        super().__init__()
        self.carte = Carte23(scene, actif)
        self.scoring = ""

    def inutile(self, noeud, commande):
        if noeud not in self.sans_effet and len(self.sans_effet) >= 32:
            del self.sans_effet[next(iter(self.sans_effet))]
        if noeud in self.sans_effet and len(self.sans_effet[noeud]) >= 10:
            compteur = self.sans_effet[noeud]
            if commande[:60] not in compteur:
                del compteur[min(compteur, key=compteur.get)]
        super().inutile(noeud, commande)

    def exemple(self, signature, ops):
        if signature and signature not in self.exemples and len(self.exemples) >= 96:
            faible = min(self.exemples, key=lambda s: (self.gains[s] + self.compteurs[s]))
            del self.exemples[faible]
        super().exemple(signature, ops)

    def playbook(self, etat, plan, ecrire, *, t=None, exploration=""):
        def commande_compacte(ops):
            # Keep complete commands in the fixed budget, including multi-input examples.
            return ecrire(borner23(ops, calme=True)) if ops else ""

        lignes = super().playbook(etat, plan, commande_compacte, t=t, exploration=exploration).splitlines()
        fixes = []
        autres = []
        for ligne in lignes:
            if ligne.startswith("PROVEN:"):
                entrees = ligne.removeprefix("PROVEN: ").split(" | ")
                valides = [x for x in entrees if 0 < len(x) <= 68]
                if valides:
                    fixes.append("PROVEN: "+" | ".join(valides))
            elif ligne.startswith(("STATE:", "PLAN:", "NEVER_DO:")):
                fixes.append(ligne)
            else:
                autres.append(ligne)
        if self.scoring:
            autres.insert(0, "SCORING: "+self.scoring)
        for ligne in autres:
            if len("\n".join([*fixes, ligne])) <= 760:
                fixes.append(ligne)
        return "\n".join(fixes)


class Coach23(Coach22):
    def lancer(self, partie, t, systeme, images, texte, **options):
        return super().lancer(partie, t, COACH23, images, texte, **options)


class AgentPhase23(AgentPhase22):
    def __init__(self, client=None, *, micro=False):
        self.micro23 = micro
        super().__init__(client, reflexion_calme=True, coach_adaptatif=True, visee_clic=True,
                         feedback_causal=True, fenetre_vues_large=True)
        self.coach = Coach23(self.client)

    def _nouvelle(self):
        super()._nouvelle()
        self.suivi = Suivi23()
        self.memoire = Memoire23(lambda: self.scene, lambda: self.jeu_t is not None and not self._inactif22())
        self.appels23 = self.hybrides23 = self.sondes23 = 0
        self.sonde_t23 = self.degel_t23 = -20.

    def _fin_de_vie(self, *args, **kwargs):
        ancien = self.suivi
        super()._fin_de_vie(*args, **kwargs)
        if self.suivi is not ancien:
            self.suivi = Suivi23()

    def _clore(self, entree):
        if entree and (entree.get("inactif23") or (
                entree["change"] is not None and entree["change"] < .002 and
                any(_pointeur23(op) for op in entree["prog"]))):
            super()._clore(entree)

    def _envoyer(self, ops, mode, largeur, hauteur, t, cle, *, reflexion=False):
        if not self.avec_souris:
            ops = [op for op in ops if not _pointeur23(op)]
        action = super()._envoyer(ops, mode, largeur, hauteur, t, cle, reflexion=reflexion)
        self.suivant["inactif23"] = self._inactif22()
        self.hybrides23 += mode == "acteur" and any(op.touches for op in ops) and any(
            _pointeur23(op) for op in ops)
        return action

    def _hors_journal22(self, choix, largeur, hauteur, t, cle):
        ops, cadre = choix or ([], None)
        if not self.avec_souris and any(_pointeur23(op) for op in ops):
            ops = self._alternative22(cle)
        return super()._hors_journal22((ops, cadre), largeur, hauteur, t, cle)

    def _alertes(self, refus, cle):
        alerte = [f"The game refused your previous input: {refus}"] if refus else []
        if self.fige >= 3 and self._inactif22():
            alerte.append("Screen unchanged. Try a different visible button or named start key."
                          if self.avec_souris else "Screen unchanged. Try the named start key, Enter or Space.")
        return "\n".join(alerte)

    def _vains23(self, cle):
        return [cmd for cmd in self.memoire.echecs_locaux(cle, ecrire21) if self._inactif22() or (
            self.memoire.sans_effet[cle][cmd] >= 2 and
            any(_pointeur23(op) for op in lire21(cmd)) and not any(op.touches for op in lire21(cmd)))]

    def _degel23(self, t, cle):
        dernieres = [e for e in self.journal if e["cle"] == cle and e["ops"] and
                     e["change"] is not None][-5:]
        if (len(dernieres) != 5 or self.scene.delta >= .002 or self.scene.camera or
                t-self.degel_t23 < 8. or (self.statistiques["degel_boucle22"]+1)*20 >= self.appels23 or
                any(e["change"] >= .002 or e.get("score_delta") for e in dernieres)):
            return ""
        hausse = self.memoire.score_hausse_t
        if hausse is not None and hausse >= dernieres[0]["t"]:
            return ""
        self.degel_t23 = t
        self.statistiques["degel_boucle22"] += 1
        return commande_test22(dernieres[-1]["cmd"])

    def _repli22(self, cle):
        return self._alternative22(cle), "alternative"

    def _sonder(self, t):
        if (not self.sondage or self.jeu_t is None or self._inactif22() or self.scene.camera or
                any(self.camera_recente) or self.memoire.carte.defile(t) or
                self.suivi.contact(t) is not None or self.suivi.autonomes(t, self.preuve_jeu_t22 == t) or
                self.avec_souris and not self.directions or t-self.sonde_t23 < 2.):
            return None
        debut = max(self.jeu_t, self.coach_ecran_t22)
        if not 2. <= t-debut <= 20.:
            return None
        recentes = [e for e in self.journal if e["mode"] == "acteur" and e["t"] >= debut and e["ops"] and
                    e["change"] is not None][-2:]
        if len(recentes) < 2 or any(e["change"] >= .002 or e.get("score_delta") for e in recentes):
            return None
        touches = {k for e in self.journal if e["t"] >= debut for op in e["prog"] for k in op.touches}
        options = [*self.sondes_touches, *(DIRECTIONS_CLAVIER22[:4] if not self.avec_souris else ())]
        for k in options:
            marque = (self.cle_vue, k)
            if k not in touches and k not in self.risques22 and marque not in self.sondages_vus:
                self.sondages_vus.add(marque)
                self.sonde_t23, self.sondes23 = t, self.sondes23+1
                return f"hold {k} 200"
        return None

    def _noter22(self, texte, t, quand, cle, *, autopsie=False):
        match = SCORING23.search(texte)
        if match:
            regle = match[1].strip()
            if regle.casefold().strip(". ") not in VIDE_CHAMP22 and not CHAMPS23.match(regle):
                self.memoire.scoring = regle[:96]
        lignes = []
        for ligne in texte.splitlines():
            if ligne.strip().upper().startswith("TEST:"):
                commande = ligne.split(":", 1)[1].partition("=>")[0]
                ops = normaliser_test22(commande)
                touches = {k.casefold() for op in ops for k in op.touches}
                risquee = touches & (INTERDITES_TEST22 | {k.casefold() for k in self.risques22})
                if (not ops or risquee or sum(_cout23(op) for op in ops) > 800 or
                        (not self.avec_souris and any(_pointeur23(op) for op in ops)) or
                        self._commande_vaincue22(cle, ops)):
                    continue
            lignes.append(ligne)
        super()._noter22("\n".join(lignes), t, quand, cle, autopsie=autopsie)

    def _vues23(self, image, info, t, autonome):
        vues, age = [], None
        actif = not self._inactif22()
        if (self.deux_vues and actif and autonome and self.latences_acteur22 and
                median(self.latences_acteur22) <= 380.):
            candidats = [(t-quand, jpeg) for quand, jpeg in self.images
                         if .30 <= t-quand <= 1.05 and quand >= max(self.rupture_t, self.mort_t)]
            if candidats:
                age, jpeg = min(candidats, key=lambda item: abs(item[0]-.5))
                with Image.open(io.BytesIO(jpeg)) as source:
                    vues.append(self._vue(source.convert("RGB"), 320, grille=False))
        self.statistiques["deux_vues22"] += age is not None
        self.dt_vues22.append(round(age, 3) if age is not None else None)
        cote = COTE_VIF22 if actif and (autonome or self.scene.bouge) else COTE21
        vue = self._vue(image, cote, grille=False)
        cible = self._cible22(info, image, t) if self.avec_souris else None
        if self.avec_souris:
            grille23(vue)
        vues.append(viseur22(vue, cible) if cible else vue)
        return vues, cible

    def _acteur22(self, image, info, t, refus, cle, vif):
        etat = ("over" if self.en_game_over else self.ecrans[self.menu]["genre"]
                if self.menu is not None else self.etat_coach or "playing")
        if self.bloc_fixe is None:
            fixe = [self._brief(info), "Images show the game area."]
            if self.touches_brief:
                fixe.append("Keys this game names: "+" ".join(self.touches_brief))
            if self.avec_souris:
                fixe.append("Thin grid and edge marks show pointer coordinates 0 to 999.")
            else:
                fixe.append("Only keyboard input is available.")
            self.bloc_fixe = "\n".join(fixe)
        if self.bloc_memoire is None or self.etat_memoire != etat:
            self.bloc_memoire = "PLAYBOOK / MEMORY:\n"+self.memoire.playbook(etat,self.plan,ecrire21)
            self.etat_memoire = etat
        calme = self._jeu_calme22(t)
        micro = calme and self.micro23
        autonome = self.scene.camera or bool(self.suivi.autonomes(t, self.preuve_jeu_t22 == t))
        contact = self.suivi.contact(t)
        vues, cible = self._vues23(image, info, t, autonome)
        dyn = ["Images: earlier, then NOW." if len(vues)==2 else "Image: NOW.",
               self._temps(info,t), "Recent inputs (oldest first):\n"+self._journal_acteur22(4)]
        if cible:
            dyn.append(f"Last pointer target (crosshair): {cible}")
        effets = self.suivi.controles()
        if effets:
            dyn.append("PROVEN_CONTROLS: "+effets)
        exploration = self.memoire.carte.exploration(t, self.directions)
        if exploration:
            dyn.append("EXPLORATION: "+exploration[:130])
        vains = self._vains23(cle)
        if vains:
            dyn.append("no effect on this screen: "+" | ".join(vains))
        test = self.memoire.experience
        if test and t-test["t"] <= 10. and (contact is None or contact > 1.2):
            dyn.append("TEST: "+test["texte"])
        alertes = self._alertes(refus, cle)
        if alertes:
            dyn.append("WARNING: "+alertes)
        if micro:
            dyn.append("WHY: one sentence, at most 12 words. Then CMD: 1 to 3 short commands, at most 900 ms total.")
        else:
            dyn.append("Reply with ONE direct command line.")
            if calme:
                dyn.append("Use 1 to 3 short commands, at most 900 ms total.")
        if not calme and etat == "playing" and (vif or autonome or contact is not None):
            if self.avec_souris and self.directions:
                dyn.append(CADENCE_HYBRIDE23)
            elif not self.avec_souris:
                dyn.append(CADENCE_CLAVIER23)
        self.appels23 += 1
        gel = self._degel23(t, cle)
        if gel:
            dyn.append("The last input made no progress for five decisions. Try a different command now.")
        dyn.append("Your commands:")
        blocs = (self.bloc_fixe, self.bloc_memoire, "\n".join(dyn))
        texte = blocs if isinstance(self.client, Client22) else "\n".join(blocs)
        debut = perf_counter()
        try:
            self.appels_calmes22 += calme
            reponse, coupe = self._demander(ACTEUR23, vues, texte, 64 if micro else 56,
                                            ligne="plan" if micro else True, temperature=.35 if gel else 0.)
        except Exception as erreur:
            self.statistiques["erreurs_inference"] += 1
            self.erreurs_vlm = (self.erreurs_vlm+[f"{type(erreur).__name__}: {erreur}"[:160]])[-12:]
            self.pannes += 1
            if self.pannes >= PANNES22:
                self.pause_modele = t+min(PAUSE_MAX22, 2.**(self.pannes-PANNES22+1))
                self.statistiques["disjoncteur22"] += 1
            return None
        finally:
            self.latences_inference_ms.append((perf_counter()-debut)*1000)
        self.pannes = 0
        self.statistiques["reponses"] += 1
        self.latences_acteur22.append(self.latences_inference_ms[-1])
        self.statistiques["reponse_vide"] += not reponse.strip()
        self.statistiques["coupes22"] += coupe
        ops = lire23(reponse, avec_souris=self.avec_souris, calme=calme, coupe=coupe)
        if gel and commande_test22(ecrire21(ops)) == gel:
            return ""
        return ecrire21(ops)

    def bilan22(self, t=None):
        return {**super().bilan22(t), "appels23": self.appels23, "hybrides23": self.hybrides23,
                "sondes23": self.sondes23, "memoire_chars": len(self.bloc_memoire or "")}
