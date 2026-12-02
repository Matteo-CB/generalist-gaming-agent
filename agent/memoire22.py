"""Phase 22 memory: what one game taught, kept for the whole game.

A map of the screens seen (which input led from one to another, what was tried where), the score readings and
their trend, the inputs that paid, what ended a life, what did nothing on a screen. The actor is not handed all
of it: `briefing` cuts it to a few lines. Nothing here knows a game."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
from PIL import Image


COLONNES22, LIGNES22 = 48, 30     # colour cells of a screen's print
ECART22 = 24                      # colour distance (0-255) under which two cells are the same
MEME22 = .88                      # share of same cells for the same screen
NOEUDS22 = 48                     # screens kept; past that the oldest least-seen one is forgotten
DEFILE22 = 12                     # new screens within DEFILE_S22: a scrolling view, a map means nothing
DEFILE_S22 = 30.
LIGNE22 = 150                     # characters of one line of the briefing
BRIEFING22 = 720                  # characters of the whole briefing: about 180 tokens
NOMBRE_SCORE22 = re.compile(r"-?\d[\d,. ]*")
ZONES22 = (("left", "centre", "right"), ("top", "middle", "bottom"))


def empreinte22(image):
    """The print of a screen: its coarse colours, the same under a timer or a sprite that moved."""
    return np.asarray(image.resize((COLONNES22, LIGNES22), Image.BOX), dtype=np.int16).reshape(-1, 3)


def ressemblance22(a, b):
    """Share of the cells of two prints that show the same colour."""
    return float((np.abs(a-b).max(1) <= ECART22).mean())


def signature22(ops):
    """What a program was, for the map and the ledgers: its keys, or where it clicked (one of nine zones)."""
    touches, zones = [], []
    for o in ops or ():
        touches += [t for t in o.touches if t not in touches]
        if o.nom in ("clic", "clics", "glisser") or o.boutons:
            if o.xy:
                zone = f"{ZONES22[1][min(2, o.xy[1]*3//1000)]}-{ZONES22[0][min(2, o.xy[0]*3//1000)]}"
                zones += [zone] if zone not in zones else []
    parties = (["+".join(sorted(touches))] if touches else [])+[f"click {z}" for z in zones[:2]]
    return " & ".join(parties)


def nombre22(texte):
    """The number a score reading shows ('$1,250', 'Level 2 - 340 pts' -> the first one), or None."""
    trouve = NOMBRE_SCORE22.search(texte or "")
    if not trouve:
        return None
    brut = trouve.group(0).strip().replace(" ", "")
    if re.fullmatch(r"-?\d{1,3}([,.]\d{3})+", brut):
        brut = brut.replace(",", "").replace(".", "")
    try:
        return float(brut.replace(",", "."))
    except ValueError:
        return None


class Carte22:
    """The screens of one game as a graph: visits, what was tried on each, where each input led."""

    def __init__(self):
        self.noeuds = []                  # {"id", "print", "visites", "t0", "t", "essais": Counter, "vers": {sig: Counter}}
        self.ici, self.suivant_id, self.naissances = None, 1, []
        self.nouveau_t = None             # game time of the last screen never seen before

    def voir(self, empreinte, t, signature=""):
        """The node of this frame; a change of node is credited to `signature`, the input that was running."""
        noeud = max(self.noeuds, key=lambda n: ressemblance22(n["print"], empreinte), default=None)
        if noeud is None or ressemblance22(noeud["print"], empreinte) < MEME22:
            noeud = {"id": self.suivant_id, "print": empreinte, "visites": 0, "t0": t, "t": t, "essais": Counter(),
                     "vers": {}}
            self.suivant_id += 1
            self.noeuds.append(noeud)
            self.naissances = [n for n in self.naissances if t-n <= DEFILE_S22]+[t]
            self.nouveau_t = t
            if len(self.noeuds) > NOEUDS22:
                self.noeuds.remove(min((n for n in self.noeuds if n is not noeud), key=lambda n: (n["visites"], n["t"])))
        avant = self.ici
        if avant is not noeud:
            noeud["visites"] += 1
            if avant is not None and signature:
                avant["vers"].setdefault(signature, Counter())[noeud["id"]] += 1
        noeud["t"], self.ici = t, noeud
        return noeud

    def essayer(self, signature):
        if self.ici is not None and signature:
            self.ici["essais"][signature] += 1

    def defile(self, t):
        return sum(1 for n in self.naissances if t-n <= DEFILE_S22) >= DEFILE22

    def exploration(self, t, directions=()):
        """One line for the actor: where it is, where each input led from here, what was not tried yet."""
        if self.ici is None or len(self.noeuds) < 2 or self.defile(t):
            return ""
        n = self.ici
        parties = [f"screen {n['id']} of {len(self.noeuds)} seen, visit {n['visites']}"]
        sorties = [f"{sig}->screen {max(vers, key=vers.get)}" for sig, vers in n["vers"].items()][:4]
        if sorties:
            parties.append("exits found: "+", ".join(sorties))
        restes = [f"{sig} x{k}" for sig, k in n["essais"].most_common(6) if sig not in n["vers"] and k >= 3][:3]
        if restes:
            parties.append("tried here without leaving: "+", ".join(restes))
        neufs = [d for d in directions if not any(d in sig.split("+") for sig in n["essais"])][:4]
        if neufs:
            parties.append("not tried here: "+", ".join(neufs))
        visites = {m["id"]: m["visites"] for m in self.noeuds}
        cibles = [(visites.get(max(vers, key=vers.get), 0), sig) for sig, vers in n["vers"].items()]
        if cibles and n["visites"] >= 3 and not neufs:
            parties.append(f"least visited from here: via {min(cibles)[1]}")
        return "; ".join(parties)


class Memoire22:
    """The ledgers of one game."""

    def __init__(self):
        self.carte = Carte22()
        self.lectures = []                # (game seconds, number)
        self.gains = Counter()            # signature -> times a score the coach read rose while it was in use
        self.compteurs = Counter()        # signature -> times a counter on the screen changed while it ran
        self.exemples = {}                # signature -> a program that had it
        self.morts = Counter()            # cause -> times
        self.mort_t = {}
        self.sans_effet = {}              # screen id -> Counter of programs that changed nothing there
        self.appris = []                  # the coach's findings, the last distinct ones
        self.vies, self.debut_vie = [], None
        self.hausse_t = None              # game time of the last score rise

    # ---- what happened ----
    def lecture(self, t, texte, signatures=()):
        """A score the coach read. A rise is credited to the inputs used since the previous reading."""
        valeur = nombre22(texte)
        if valeur is None:
            return
        if self.lectures and valeur > self.lectures[-1][1]:
            self.hausse_t = t
            for signature in set(signatures):
                self.gains[signature] += 2
        if self.debut_vie is None:
            self.debut_vie = valeur
        self.lectures = (self.lectures+[(t, valeur)])[-40:]

    def compteur(self, t, ops, signature):
        """A counter on the screen changed while this program ran. It may be the score, and as well a timer, the
        lives or a stock: it is kept apart from the rises the coach read and never called a gain."""
        if signature:
            self.compteurs[signature] += 1
            self.exemples.setdefault(signature, ops)
            self.hausse_t = t

    def exemple(self, signature, ops):
        if signature and ops:
            self.exemples[signature] = ops

    def mort(self, t):
        """A life ended: what it brought is kept."""
        if self.lectures and self.debut_vie is not None:
            self.vies = (self.vies+[self.lectures[-1][1]-self.debut_vie])[-12:]
            self.debut_vie = self.lectures[-1][1]

    def cause(self, t, cause):
        """The coach's reading of what ended a life."""
        cause = re.sub(r"\s+", " ", cause or "").strip(" .").lower()[:70]
        if cause and cause not in ("none", "no", "?", "n/a", "nothing"):
            self.morts[cause] += 1
            self.mort_t[cause] = t

    def inutile(self, noeud, commande):
        if noeud is not None and commande:
            self.sans_effet.setdefault(noeud, Counter())[commande[:60]] += 1

    def apprendre(self, texte):
        texte = re.sub(r"\s+", " ", texte or "").strip()[:LIGNE22]
        if texte and texte not in self.appris:
            self.appris = (self.appris+[texte])[-3:]

    # ---- what it comes to ----
    def tendance(self, t):
        """'score 340, +120/min, best run +200, flat for 25 s': the readings as one phrase."""
        if not self.lectures:
            return ""
        parties = [f"score {self.lectures[-1][1]:g}"]
        anciennes = [l for l in self.lectures if t-l[0] <= 60.]
        if len(anciennes) >= 2 and anciennes[-1][0] > anciennes[0][0]:
            parties.append(f"{(anciennes[-1][1]-anciennes[0][1])*60/(anciennes[-1][0]-anciennes[0][0]):+.0f}/min")
        if self.vies:
            parties.append(f"best run +{max(self.vies):g}")
        if self.stagnation(t) >= 20.:
            parties.append(f"flat for {self.stagnation(t):.0f} s")
        return ", ".join(parties)

    def stagnation(self, t):
        """Game seconds since the score last rose (since the first reading when it never did)."""
        if self.hausse_t is not None:
            return max(0., t-self.hausse_t)
        return max(0., t-self.lectures[0][0]) if self.lectures else 0.

    def gagnants(self, ecrire):
        return [ecrire(self.exemples[s])[:48] if s in self.exemples else s
                for s, _ in self.gains.most_common(4)]

    def comptes(self, ecrire):
        """The inputs a counter changed with, those the score was read to rise with left out."""
        return [ecrire(self.exemples[s])[:48] if s in self.exemples else s
                for s, _ in self.compteurs.most_common(6) if s not in self.gains][:3]

    def mortels(self):
        return [c for c, _ in sorted(self.morts.items(), key=lambda m: (-m[1], -self.mort_t[m[0]]))[:4]]

    def morts_ici(self, noeud):
        return [c for c, k in self.sans_effet.get(noeud, Counter()).most_common(4) if k >= 1]

    def briefing(self, t, etat, controles, directions, plan, ecrire):
        """What the actor is told, a few lines at most: state, verified controls, where to explore, what paid,
        what never to do, the plan."""
        ici = self.carte.ici["id"] if self.carte.ici else None
        lignes = [f"STATE: {etat}"+(f" ({self.tendance(t)})" if self.tendance(t) else "")]
        if controles:
            lignes.append("CONTROLS_VERIFIED: "+controles)
        exploration = self.carte.exploration(t, directions)
        if exploration:
            lignes.append("EXPLORATION: "+exploration)
        gagnants = self.gagnants(ecrire)
        if gagnants:
            lignes.append("PROVEN (raised the score): "+" | ".join(gagnants[:3]))
        elif self.comptes(ecrire):
            lignes.append("A counter changed (score, lives or timer?) with: "+" | ".join(self.comptes(ecrire)[:2]))
        jamais = [f"died from: {'; '.join(self.mortels()[:2])}"] if self.morts else []
        vains = [c for c in self.morts_ici(ici) if c[:48] not in gagnants]      # what paid is not said to fail
        if vains:
            jamais.append("no effect on this screen: "+" | ".join(vains[:3]))
        lignes += [f"NEVER_DO: {j}" for j in jamais]
        if plan:
            lignes.append("PLAN: "+plan)
        lignes = [l[:LIGNE22+40 if l.startswith("PLAN") else LIGNE22] for l in lignes]
        while len("\n".join(lignes)) > BRIEFING22 and len(lignes) > 2:
            del lignes[-2]                                         # the plan and the state go last
        return "\n".join(lignes)[:BRIEFING22]

    def resume(self, t, ecrire):
        """The same ledgers for the coach, which reasons over the whole game."""
        lignes = []
        if self.tendance(t):
            lignes.append("Score trend: "+self.tendance(t))
        if self.appris:
            lignes.append("Learned earlier: "+" / ".join(self.appris))
        if self.gains:
            lignes.append("Inputs in use when the score rose: "+" | ".join(self.gagnants(ecrire)))
        if self.comptes(ecrire):
            lignes.append("Inputs in use when a counter on the screen changed (score, lives or a timer: check which): "
                          + " | ".join(self.comptes(ecrire)))
        if self.morts:
            lignes.append("What ended a life so far: "+"; ".join(f"{c} (x{self.morts[c]})" for c in self.mortels()))
        if len(self.carte.noeuds) >= 2 and not self.carte.defile(t):
            lignes.append(f"Screens seen: {len(self.carte.noeuds)}; "+self.carte.exploration(t))
        return "\n".join(l[:260] for l in lignes)
