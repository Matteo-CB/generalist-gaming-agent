"""Tools of Phase 26B that are not a tile world: a sandbox for short scripts, a learnt board simulator,
the economy of what clicks buy, an archive of the states seen, a watchdog and the silent telemetry.

Scripts never run in the agent's process: they go to a separate interpreter with a memory limit, are checked
node by node before they leave, and a script that takes more than a quarter of a second is killed with its
interpreter, which is started again. What they may call is a small set of read-only primitives.
"""
import ast
from collections import Counter, deque
from dataclasses import dataclass, field
import json
import math
import os
import queue
import subprocess
import sys
import tempfile
import threading
from time import perf_counter

import numpy as np

DELAI_BAC26B = .25               # seconds a script may take before its interpreter is killed
MEMOIRE_BAC26B = 512             # megabytes of address space the interpreter may map
CWM_SEUIL26B = .85               # delta-F1 a simulator must reach on the cells that really changed
ARCHIVE26B = 500                 # states the archive keeps
CHIEN26B = (12., 30., 60.)       # seconds without progress at which the watchdog rises one level
RETOUR26B = .7                   # share of the time left a purchase may take to pay itself back
GARDE_MS26B = .25                # seconds between a click and the reading of what it changed
PRIMITIVES26B = ("find_entities", "grid_bfs", "simulate_push", "rank_upgrades", "contact_history", "room_graph")
_INTERDITS26B = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.With, ast.AsyncWith, ast.Try,
                 ast.Raise, ast.ClassDef, ast.AsyncFunctionDef, ast.Await, ast.Yield, ast.YieldFrom, ast.Delete)
_NOMS26B = frozenset(("abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len", "list", "max", "min",
                      "range", "reversed", "round", "set", "sorted", "sum", "tuple", "zip", "True", "False", "None",
                      "state", "action", "result", *PRIMITIVES26B))


def valider_ast26b(code, *, lignes=40):
    """Raise ValueError unless `code` is a short script made of plain expressions, loops and assignments.

    No import, no attribute that starts with an underscore, no name outside the primitives, the builtins
    listed above and what the script itself defines."""
    if len(code) > 4000 or code.count("\n") >= lignes:
        raise ValueError("script too long")
    try:
        arbre = ast.parse(code)
    except SyntaxError as erreur:
        raise ValueError(f"syntax: {erreur.msg}") from None
    definis = set()
    for noeud in ast.walk(arbre):
        if isinstance(noeud, (ast.Name,)) and isinstance(noeud.ctx, ast.Store):
            definis.add(noeud.id)
        elif isinstance(noeud, ast.FunctionDef):
            definis.add(noeud.name)
            definis.update(a.arg for a in noeud.args.args)
        elif isinstance(noeud, ast.arg):
            definis.add(noeud.arg)
        elif isinstance(noeud, ast.comprehension):
            definis.update(n.id for n in ast.walk(noeud.target) if isinstance(n, ast.Name))
    for noeud in ast.walk(arbre):
        if isinstance(noeud, _INTERDITS26B):
            raise ValueError(f"forbidden: {type(noeud).__name__}")
        if isinstance(noeud, ast.Attribute) and (noeud.attr.startswith("_") or noeud.attr in (
                "format", "mro", "gi_frame", "f_globals", "f_builtins")):
            raise ValueError(f"forbidden attribute: {noeud.attr}")
        if isinstance(noeud, ast.Name) and noeud.id not in _NOMS26B and noeud.id not in definis:
            raise ValueError(f"unknown name: {noeud.id}")
        if isinstance(noeud, ast.Constant) and isinstance(noeud.value, str) and "__" in noeud.value:
            raise ValueError("forbidden text")
    return arbre


ENFANT26B = r'''
import json, sys
try:
    import resource
    limite = int(sys.argv[1])*1024*1024
    resource.setrlimit(resource.RLIMIT_AS, (limite, limite))
    print(json.dumps({"pret": True, "rlimit": limite}), flush=True)
except Exception as erreur:
    print(json.dumps({"pret": True, "rlimit": None, "raison": type(erreur).__name__}), flush=True)

def primitives(state):
    def find_entities(kind=None, color=None):
        return [e for e in state.get("entities", []) if (kind is None or e.get("kind") == kind)
                and (color is None or e.get("color") == color)]
    def grid_bfs(start, goal):
        libres = {tuple(c) for c in state.get("free", [])}
        start, goal = tuple(start), tuple(goal)
        parents, file = {start: None}, [start]
        while file:
            n = file.pop(0)
            if n == goal:
                pas = []
                while parents[n] is not None:
                    p = parents[n]
                    pas.append([n[0]-p[0], n[1]-p[1]])
                    n = p
                return pas[::-1]
            for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                v = (n[0]+dr, n[1]+dc)
                if v in libres and v not in parents and len(parents) < 20000:
                    parents[v] = n
                    file.append(v)
        return None
    def simulate_push(player, boxes, move):
        libres = {tuple(c) for c in state.get("free", [])}
        boxes = {tuple(b) for b in boxes}
        v = (player[0]+move[0], player[1]+move[1])
        if v not in libres:
            return None
        if v in boxes:
            w = (v[0]+move[0], v[1]+move[1])
            if w not in libres or w in boxes:
                return None
            boxes = (boxes-{v}) | {w}
        return [list(v), sorted(list(b) for b in boxes)]
    def rank_upgrades(time_left):
        offres = []
        for u in state.get("upgrades", []):
            gain = u.get("rate_gain") or 0.
            retour = u["cost"]/gain if gain > 0 else float("inf")
            if retour <= 0.7*time_left:
                offres.append((retour, u["id"]))
        return [i for _, i in sorted(offres)]
    def contact_history(n=10):
        return state.get("contacts", [])[-n:]
    def room_graph():
        return state.get("rooms", {})
    return {"find_entities": find_entities, "grid_bfs": grid_bfs, "simulate_push": simulate_push,
            "rank_upgrades": rank_upgrades, "contact_history": contact_history, "room_graph": room_graph}

SURS = {k: __builtins__.__dict__[k] if hasattr(__builtins__, "__dict__") else __builtins__[k] for k in (
    "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len", "list", "max", "min", "range",
    "reversed", "round", "set", "sorted", "sum", "tuple", "zip")}
for ligne in sys.stdin:
    try:
        demande = json.loads(ligne)
        espace = {"__builtins__": SURS, "state": demande.get("state") or {}, "action": demande.get("action"),
                  "result": None}
        espace.update(primitives(espace["state"]))
        exec(compile(demande["code"], "<script>", "exec"), espace)
        sortie = espace.get("result")
        if demande.get("appel"):
            sortie = [espace[demande["appel"]](*args) for args in demande.get("arguments", [])]
        print(json.dumps({"ok": True, "result": sortie}), flush=True)
    except MemoryError:
        print(json.dumps({"ok": False, "erreur": "MemoryError"}), flush=True)
    except Exception as erreur:
        print(json.dumps({"ok": False, "erreur": type(erreur).__name__+": "+str(erreur)[:120]}), flush=True)
'''


class Bac26b:
    """The duck harness: one separate interpreter, fresh (never a fork of a process that holds threads),
    address space capped where the system allows it, killed and started again when a script overstays."""

    def __init__(self, memoire_mo=MEMOIRE_BAC26B, delai=DELAI_BAC26B):
        self.memoire_mo, self.delai = memoire_mo, delai
        self.proc, self.sorties, self.rlimit = None, None, None
        self.compte = Counter()
        self.verrou = threading.Lock()

    def _lire(self, proc, sorties):
        for ligne in proc.stdout:
            sorties.put(ligne)
        sorties.put(None)

    def demarrer(self, attente=6.):
        self.fermer()
        self.proc = subprocess.Popen([sys.executable, "-I", "-c", ENFANT26B, str(self.memoire_mo)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, encoding="utf-8", bufsize=1)
        self.sorties = queue.Queue()
        threading.Thread(target=self._lire, args=(self.proc, self.sorties), daemon=True).start()
        self.compte["demarrages"] += 1
        try:
            pret = json.loads(self.sorties.get(timeout=attente) or "{}")
            self.rlimit = pret.get("rlimit")
            return bool(pret.get("pret"))
        except (queue.Empty, ValueError):
            self.fermer()
            return False

    def vivant(self):
        return self.proc is not None and self.proc.poll() is None

    def executer(self, code, state=None, *, action=None, appel=None, arguments=None):
        """(True, result) or (False, reason). The script is checked here, run there."""
        try:
            valider_ast26b(code)
        except ValueError as erreur:
            self.compte["refuses"] += 1
            return False, str(erreur)
        with self.verrou:
            if not self.vivant() and not self.demarrer():
                return False, "sandbox unavailable"
            demande = {"code": code, "state": state or {}, "action": action}
            if appel:
                demande.update(appel=appel, arguments=arguments or [])
            try:
                self.proc.stdin.write(json.dumps(demande)+"\n")
                self.proc.stdin.flush()
                ligne = self.sorties.get(timeout=self.delai)
            except queue.Empty:                              # join(0.25) -> kill() + respawn
                self.compte["tues"] += 1
                self.fermer()
                self.demarrer()
                return False, "timeout"
            except (OSError, ValueError):
                self.fermer()
                return False, "sandbox died"
            if ligne is None:
                self.compte["morts"] += 1
                self.fermer()
                return False, "sandbox died"
            reponse = json.loads(ligne)
            self.compte["executes"] += 1
            return (True, reponse.get("result")) if reponse.get("ok") else (False, reponse.get("erreur", "error"))

    def fermer(self):
        proc, self.proc = self.proc, None
        if proc is not None:
            try:
                proc.kill()
                proc.wait(timeout=2.)
            except Exception:
                pass
            for flux in (proc.stdin, proc.stdout):
                try:
                    flux.close()
                except Exception:
                    pass


class OutilsSession26b:
    """SessionToolCache: a script that worked once for (mode, room, objective) runs again without the model."""

    def __init__(self, bac):
        self.bac, self.scripts = bac, {}
        self.compte = Counter()

    def apprendre(self, cle, code, state):
        ok, resultat = self.bac.executer(code, state)
        self.compte["essais"] += 1
        if ok and resultat is not None:
            self.scripts[cle] = code
            self.compte["retenus"] += 1
            return resultat
        return None

    def rejouer(self, cle, state):
        code = self.scripts.get(cle)
        if code is None:
            return None
        ok, resultat = self.bac.executer(code, state)
        self.compte["rejoues"] += int(ok)
        if not ok or resultat is None:
            del self.scripts[cle]
            return None
        return resultat


# ---- CWM-lite: a simulator of a board with no player, kept only if it predicts what changes ----

def delta_f1_26b(transitions, simuler):
    """F1 of the changed cells: a cell counts when the simulator said it would change and to what.

    The whole board would flatter a simulator that predicts nothing: most cells never change."""
    vrais = predits = justes = 0
    for avant, action, apres in transitions:
        avant, apres = np.asarray(avant), np.asarray(apres)
        try:
            prevu = np.asarray(simuler(avant.tolist(), action))
        except Exception:
            prevu = avant
        if prevu.shape != avant.shape:
            prevu = avant
        change, dit = apres != avant, prevu != avant
        vrais += int(change.sum())
        predits += int(dit.sum())
        justes += int((dit & change & (prevu == apres)).sum())
    if not vrais:
        return 0.
    precision, rappel = (justes/predits if predits else 0.), justes/vrais
    return 2*precision*rappel/(precision+rappel) if precision+rappel else 0.


class Cwm26b:
    def __init__(self, seuil=CWM_SEUIL26B, memoire=60):
        self.seuil = seuil
        self.transitions = deque(maxlen=memoire)
        self.gains = deque(maxlen=memoire)
        self.simuler, self.f1, self.rustines = None, 0., 0
        self.compte = Counter()

    def noter(self, avant, action, apres, gain=0.):
        self.transitions.append((np.asarray(avant).copy(), action, np.asarray(apres).copy()))
        self.gains.append(float(gain))
        if self.simuler is not None and len(self.transitions) % 8 == 0:
            self.f1 = delta_f1_26b(self.transitions, self.simuler)
            if self.f1 < self.seuil:                         # the world stopped obeying it
                self.simuler = None
                self.compte["revoques"] += 1

    def contre_exemples(self, simuler, n=3):
        mauvais = []
        for avant, action, apres in self.transitions:
            try:
                juste = np.array_equal(np.asarray(simuler(avant.tolist(), action)), apres)
            except Exception:
                juste = False
            if not juste:
                mauvais.append((avant.tolist(), action, apres.tolist()))
        return mauvais[:n]

    def proposer(self, simuler, *, rustine=False):
        """Adopt a simulator only on its delta-F1; one targeted patch is allowed, then the heuristic rules."""
        if rustine:
            if self.rustines >= 1:
                self.compte["rustines_refusees"] += 1
                return False
            self.rustines += 1
        if len(self.transitions) < 4:
            return False
        f1 = delta_f1_26b(self.transitions, simuler)
        self.compte["propositions"] += 1
        if f1 >= self.seuil:
            self.simuler, self.f1 = simuler, f1
            self.compte["adoptes"] += 1
            return True
        self.compte["rejetes"] += 1
        return False

    def _valeur(self):
        """What a change is worth: gain per changed cell, learnt from the gains really read."""
        cellules = [float((a != b).sum()) for a, _, b in self.transitions]
        if sum(cellules) <= 0:
            return 0.
        return sum(self.gains)/sum(cellules)

    def planifier(self, etat, actions, profondeur=2, budget_ms=5.):
        """The action whose simulated futures change the board the most profitably, within the budget."""
        if self.simuler is None:
            return None
        fin, valeur = perf_counter()+budget_ms/1000., max(self._valeur(), 1e-3)
        etat = np.asarray(etat)

        def explorer(e, reste):
            meilleur = 0.
            for a in actions:
                if perf_counter() > fin:
                    break
                try:
                    suite = np.asarray(self.simuler(e.tolist(), a))
                except Exception:
                    continue
                if suite.shape != e.shape:
                    continue
                change = float((suite != e).sum())
                if not change:
                    continue
                total = valeur*change+(.9*explorer(suite, reste-1) if reste > 1 else 0.)
                meilleur = max(meilleur, total)
            return meilleur

        notes = {}
        for a in actions:
            try:
                suite = np.asarray(self.simuler(etat.tolist(), a))
            except Exception:
                continue
            if suite.shape != etat.shape or not (suite != etat).any():
                continue                                     # an action that changes nothing is never played
            notes[a] = valeur*float((suite != etat).sum())+.9*explorer(suite, profondeur-1)
        self.compte["plans"] += 1
        return max(notes, key=notes.get) if notes else None


class UnCoup26b:
    """The one-move fallback when no simulator passes: what each action gained and changed, on average,
    with a bonus for the actions tried the least (UCB) and nothing for those that change nothing."""

    def __init__(self):
        self.stats = {}                                      # action -> [plays, gain, plays that changed something]
        self.total = 0

    def noter(self, action, gain, change):
        s = self.stats.setdefault(action, [0, 0., 0])
        s[0] += 1
        s[1] += float(gain)
        s[2] += int(bool(change))
        self.total += 1

    def choisir(self, actions):
        meilleure, note = None, -1e18
        for a in actions:
            n, gain, vivants = self.stats.get(a, (0, 0., 0))
            if n >= 2 and not vivants:
                continue                                     # twice without any effect: dropped
            valeur = (gain/n if n else 0.)+(vivants/n if n else 1.)+math.sqrt(2*math.log(self.total+2)/(n+1))
            if valeur > note:
                meilleure, note = a, valeur
        return meilleure


# ---- the economy: what a click costs, what it gives, whether it pays back in time ----

@dataclass
class Recette26b:
    cout: dict = field(default_factory=dict)                 # counter -> amount it took
    gain: dict = field(default_factory=dict)                 # counter -> amount it gave
    n: int = 0
    taux_avant: float = 0.
    taux_apres: float | None = None
    t: float = 0.
    lieu: tuple | None = None                                # where the player stood when it worked
    echecs: int = 0                                          # times in a row it was made again and gave nothing


class Economie26b:
    """EconomicGraph: counters read off the HUD, the recipes clicks were seen to perform, their payback."""

    def __init__(self, revenu=None):
        self.series = {}                                     # counter -> deque of (t, value, maximum)
        self.recettes = {}                                   # signature -> Recette26b
        self.revenu = revenu                                 # the counter that is the score (or its rate)

    def lire(self, compteurs, t):
        for cle, (valeur, maximum) in compteurs.items():
            serie = self.series.setdefault(cle, deque(maxlen=240))
            if not serie or serie[-1][0] < t:
                serie.append((t, float(valeur), maximum))

    def valeur(self, cle):
        serie = self.series.get(cle)
        return serie[-1][1] if serie else None

    def confirme(self, cle, minimum):
        """Double confirmation: the last two reads both show at least `minimum`."""
        serie = self.series.get(cle)
        return bool(serie) and len(serie) >= 2 and serie[-1][1] >= minimum and serie[-2][1] >= minimum

    def pleins(self):
        """Counters that reached their capacity (read as X/Y): INVENTORY_FULL."""
        return sorted(cle for cle, serie in self.series.items()
                      if serie and serie[-1][2] is not None and serie[-1][1] >= serie[-1][2] > 0)

    def taux(self, cle, t, fenetre=10.):
        """Units per second the counter gained over the last `fenetre` seconds (purchases taken out)."""
        serie = [x for x in self.series.get(cle, ()) if t-fenetre <= x[0] <= t]
        if len(serie) < 2 or serie[-1][0]-serie[0][0] < 1.:
            return 0.
        hausse = sum(max(0., b[1]-a[1]) for a, b in zip(serie, serie[1:]))
        return hausse/(serie[-1][0]-serie[0][0])

    def transaction(self, signature, avant, apres, t, lieu=None):
        """A click changed counters: learn the recipe. `avant` and `apres` map counters to values."""
        cout = {k: avant[k]-apres[k] for k in avant if k in apres and apres[k] < avant[k]}
        gain = {k: apres[k]-avant[k] for k in apres if k in avant and apres[k] > avant[k]}
        connue = self.recettes.get(signature)
        achat = bool(cout) and self.revenu in cout           # paid with the score itself: its gain is an income
        if not gain and not achat:                           # a click that gives nothing is not a recipe; one
            if connue is not None:                           # that gave once and gives no more is doubted
                connue.echecs += 1
            return None
        r = self.recettes.setdefault(signature, Recette26b())
        r.cout, r.gain, r.n, r.t, r.lieu, r.echecs = cout or r.cout, gain, r.n+1, t, lieu or r.lieu, 0
        if self.revenu is not None:
            r.taux_avant = self.taux(self.revenu, t)
            r.taux_apres = None
        return r

    def mesurer(self, t):
        """Ten seconds after a purchase, what it did to the income."""
        for r in self.recettes.values():
            if r.taux_apres is None and self.revenu is not None and t-r.t >= 10.:
                r.taux_apres = self.taux(self.revenu, t)

    def retour(self, signature):
        """Seconds a purchase takes to pay itself back, None while its effect on the income is unknown."""
        r = self.recettes.get(signature)
        if r is None or r.taux_apres is None or self.revenu is None:
            return None
        prix = r.cout.get(self.revenu, 0.)
        if prix <= 0:
            return 0.                                        # paid in something else than the score: free here
        hausse = r.taux_apres-r.taux_avant
        return prix/hausse if hausse > 1e-9 else float("inf")

    def rentable(self, signature, reste_s):
        """Payback ROI: a purchase is cut when it would take more than 70 % of the time left to pay back."""
        retour = self.retour(signature)
        if retour is None:
            return reste_s >= 30.                            # never measured: worth one try while time remains
        return retour <= RETOUR26B*reste_s

    def pret(self, signature):
        """The recipe gave something, did not fail twice in a row since, and every ingredient is read twice."""
        r = self.recettes.get(signature)
        if r is None or r.echecs >= 2 or not all(self.confirme(k, v) for k, v in r.cout.items()):
            return False
        return bool(r.gain) or (r.taux_apres is not None and r.taux_apres > r.taux_avant)

    def chainage(self, but, profondeur=4):
        """Backward chaining: the recipes to perform, in order, to obtain the counter `but`."""
        plan, vus = [], set()

        def obtenir(cle, reste):
            if reste <= 0 or cle in vus:
                return
            vus.add(cle)
            for signature, r in self.recettes.items():
                if cle in r.gain:
                    for besoin, quantite in r.cout.items():
                        if (self.valeur(besoin) or 0.) < quantite:
                            obtenir(besoin, reste-1)
                    if signature not in plan:
                        plan.append(signature)
                    return
        obtenir(but, profondeur)
        return plan


class Garde26b:
    """Modal Transaction Guard: a click is a transaction. Snapshot, click, wait 250 ms, read what changed;
    a click that changed nothing is dead until what is carried changes."""

    def __init__(self):
        self.ouverte = None                                  # (signature, snapshot, t, place)
        self.mortes = {}                                     # signature -> inventory version at its death
        self.compte = Counter()

    def ouvrir(self, signature, instantane, t, lieu=None):
        self.ouverte = (signature, dict(instantane), t, lieu)
        self.compte["ouvertes"] += 1

    def juger(self, instantane, cellules, t, version, economie=None):
        """None while the 250 ms run; then ("effet", recipe or None) or ("morte", None)."""
        if self.ouverte is None or t-self.ouverte[2] < GARDE_MS26B:
            return None
        signature, avant, quand, lieu = self.ouverte
        self.ouverte = None
        change = {k for k in instantane if k in avant and instantane[k] != avant[k]}
        if not change and not cellules:
            self.mortes[signature] = version
            self.compte["mortes"] += 1
            return "morte", None
        self.compte["effets"] += 1
        recette = economie.transaction(signature, avant, instantane, quand, lieu) if economie is not None else None
        return "effet", recette

    def morte(self, signature, version):
        return self.mortes.get(signature) == version


# ---- Go-Explore: the states seen, and which deserve a return ----

class Archive26b:
    """At most 500 states, keyed by a hash of the picture with the HUD masked."""

    def __init__(self, taille=ARCHIVE26B):
        self.taille, self.cellules = taille, {}

    def voir(self, cle, score, t):
        """True when the state is new. A state keeps its best score and the number of times it was seen."""
        c = self.cellules.get(cle)
        if c is None:
            if len(self.cellules) >= self.taille:            # the most visited, least scoring state leaves
                pire = max(self.cellules, key=lambda k: (self.cellules[k][0], -self.cellules[k][1]))
                del self.cellules[pire]
            self.cellules[cle] = [1, score if score is not None else 0., t]
            return True
        c[0] += 1
        c[2] = t
        if score is not None and score > c[1]:
            c[1] = score
        return False

    def nouveaute(self, cle):
        c = self.cellules.get(cle)
        return 1. if c is None else 1./math.sqrt(c[0]+1.)

    def a_revoir(self, n=3):
        """States worth going back to: seen the least, scoring the most."""
        return sorted(self.cellules, key=lambda k: (-self.cellules[k][1]*self.nouveaute(k), self.cellules[k][0]))[:n]


class Chien26b:
    """Watchdog: 12 s without progress asks for another action, 30 s for another plan, 60 s for a way out."""

    def __init__(self, seuils=CHIEN26B):
        self.seuils, self.progres_t, self.niveau_vu = seuils, 0., 0

    def battre(self, t, progres):
        if progres:
            self.progres_t, self.niveau_vu = t, 0

    def niveau(self, t):
        return sum(1 for s in self.seuils if t-self.progres_t >= s)

    def alerte(self, t):
        """The level just reached, once per level; 0 otherwise."""
        niveau = self.niveau(t)
        if niveau > self.niveau_vu:
            self.niveau_vu = niveau
            return niveau
        return 0


class Horizon26b:
    """Horizon optimiser: what the first life taught about how long a life lasts and what it earns, to decide
    how careful the next one should be within the ten minutes of a game."""

    def __init__(self, duree=600.):
        self.duree, self.vies, self.debut, self.score0 = duree, [], 0., 0.

    def naissance(self, t, score):
        self.debut, self.score0 = t, score or 0.

    def mort(self, t, score):
        self.vies.append((t-self.debut, (score or 0.)-self.score0))

    def prudence(self, t):
        """0 (take risks) to 1 (be careful): careful when a life is long to rebuild and time is short."""
        if not self.vies:
            return .5
        duree = float(np.mean([v[0] for v in self.vies]))
        reste = max(1., self.duree-t)
        return float(min(1., max(0., duree/reste)))


# ---- options: a goal, a way to start it, to step it, to know it is over ----

@dataclass
class Option26b:
    nom: str
    initier: object                                          # state -> bool
    pas: object                                              # state -> command text or None
    finie: object                                            # state -> bool
    depuis: float = -1.


# ---- data contracts for the next phases (views, never copies) and the silent telemetry ----

@dataclass(frozen=True)
class EpisodeState:
    uid: int
    t: float
    etat: str
    temps_reel: bool
    score: float | None


@dataclass(frozen=True)
class MotTrackBuffer:
    pistes: object                                           # the tracker's own list, not a copy
    t: float


@dataclass(frozen=True)
class CausalRuleTable:
    comptes: object                                          # Croyance26b.comptes


@dataclass(frozen=True)
class GridWorldState:
    types: object                                            # the tile archetypes array of the last read
    joueur: tuple | None
    salle: int | None


@dataclass(frozen=True)
class GoExploreArchive:
    cellules: object


@dataclass(frozen=True)
class EconomicGraph:
    recettes: object
    series: object


class RewardNormalizer:
    """Running scale of the score deltas: a gain is expressed in units of what a gain usually is here."""

    def __init__(self):
        self.n, self.moyenne = 0, 0.

    def normer(self, delta):
        if delta > 0:
            self.n += 1
            self.moyenne += (delta-self.moyenne)/self.n
        return delta/self.moyenne if self.moyenne > 0 else 0.


CHAMPS_MOT26B = 20               # features of a telemetry row


class Tampon26b:
    """Ring of the last 200 frames of features, in shared memory when the system gives some, else in a
    file of the temporary directory: another process can read it without a copy."""

    def __init__(self, images=200, champs=CHAMPS_MOT26B):
        self.forme, self.i = (images, champs), 0
        self.partage = self.chemin = None
        octets = images*champs*4
        try:
            from multiprocessing import shared_memory
            self.partage = shared_memory.SharedMemory(create=True, size=octets)
            self.table = np.ndarray(self.forme, np.float32, buffer=self.partage.buf)
        except Exception:
            descripteur, self.chemin = tempfile.mkstemp(prefix="gga26b-", suffix=".bin")
            os.close(descripteur)
            self.table = np.memmap(self.chemin, np.float32, "w+", shape=self.forme)
        self.table[:] = 0.

    def ecrire(self, ligne):
        self.table[self.i % self.forme[0]] = ligne
        self.i += 1

    def dernieres(self, n):
        """The last n rows, oldest first (a copy: what is asked for leaves the ring)."""
        n = min(n, self.i, self.forme[0])
        indices = [(self.i-n+k) % self.forme[0] for k in range(n)]
        return np.array(self.table[indices])

    def fermer(self):
        self.table = None
        if self.partage is not None:
            try:
                self.partage.close()
                self.partage.unlink()
            except Exception:
                pass
            self.partage = None
        if self.chemin is not None:
            try:
                os.remove(self.chemin)
            except OSError:
                pass
            self.chemin = None


class Telemetrie26b:
    """Silent logs for later phases: what was seen, what was done, what it earned five seconds later and
    whether the player was still alive; the 0.8 s before each death; five axes of the game at 8 and 30 s."""

    def __init__(self, tampon=None):
        self.tampon = tampon or Tampon26b()
        self.attente = deque()                               # (t, features, action, score) waiting 5 s
        self.lignes = deque(maxlen=600)                      # (features, action, delta score 5 s, survived 5 s)
        self.morts = deque(maxlen=12)                        # windows of 16 frames before a death
        self.empreintes = {}                                 # 8 and 30 -> the five axes
        self.morts_t = deque(maxlen=12)

    @staticmethod
    def traits(pistes, avatar, largeur, hauteur):
        """Twenty features of a frame: the player, the four nearest things, how many things move."""
        ligne = np.zeros(CHAMPS_MOT26B, np.float32)
        vivants = [p for p in pistes if p.perdu == 0 and not p.texte and not p.decor]
        moi = next((p for p in vivants if p.id == avatar), None)
        if moi is not None:
            ligne[:4] = (moi.x/largeur, moi.y/hauteur, moi.vx/largeur, moi.vy/hauteur)
        autres = sorted((p for p in vivants if p.id != avatar),
                        key=lambda p: math.hypot(p.x-moi.x, p.y-moi.y) if moi is not None else -p.aire)[:4]
        for k, p in enumerate(autres):
            ox, oy = (moi.x, moi.y) if moi is not None else (largeur/2, hauteur/2)
            ligne[4+3*k:7+3*k] = ((p.x-ox)/largeur, (p.y-oy)/hauteur, p.vitesse/largeur)
        ligne[16:20] = (len(vivants), sum(1 for p in vivants if p.vitesse >= 8.), float(moi is not None),
                        float(np.mean([p.aire for p in vivants]))/(largeur*hauteur) if vivants else 0.)
        return ligne

    def noter(self, t, traits, action, score):
        self.tampon.ecrire(traits)
        self.attente.append((t, traits, action, score))
        while self.attente and t-self.attente[0][0] >= 5.:
            t0, x, a, s0 = self.attente.popleft()
            delta = (score-s0) if score is not None and s0 is not None else 0.
            survecu = not any(t0 < m <= t0+5. for m in self.morts_t)
            self.lignes.append((x, a, float(delta), survecu))

    def mort(self, t):
        self.morts_t.append(t)
        self.morts.append(self.tampon.dernieres(16).astype(np.float16))    # 0.8 s at 20 FPS, about 0.6 kB

    def empreinte(self, t, axes):
        for quand in (8, 30):
            if t >= quand and quand not in self.empreintes:
                self.empreintes[quand] = tuple(round(float(x), 4) for x in axes)

    def bilan(self):
        return {"lignes": len(self.lignes), "en_attente": len(self.attente), "fenetres_mort": len(self.morts),
                "octets_fenetres": int(sum(m.nbytes for m in self.morts)), "empreintes": dict(self.empreintes),
                "survie_5s": float(np.mean([l[3] for l in self.lignes])) if self.lignes else None,
                "gain_5s": float(np.mean([l[2] for l in self.lignes])) if self.lignes else None,
                "echantillon": [[round(float(x), 3) for x in self.lignes[-1][0]], str(self.lignes[-1][1])[:24],
                                self.lignes[-1][2], self.lignes[-1][3]] if self.lignes else None}
