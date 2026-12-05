"""Phase 27: a shield between a command and the game.

A command may walk the player into what has already killed it. The shield keeps one inequality, the one of a
control barrier: with h the gap between the player and a dangerous thing (their distance minus what their
sizes take), a command is safe while dh/dt + alpha*h >= 0, that is while the gap is not closing faster than
alpha times what is left of it. With alpha = 2.5 per second, the barrier is crossed exactly when the contact
is less than 0.4 s away. Then, and only then, the movement keys of the command are replaced by the direction
that leaves the largest gap; everything else in the command (fire, pointer) is kept.

It is opt-in by proof: it does nothing until the player is known (its motion followed the keys) and until a
failure of this game has shown which things were on the player when the run ended. A game where nothing
kills, or where the player is not found, never sees it. It costs a few dozen floating-point operations.
Nothing here knows a game.
"""
from __future__ import annotations

import math
from collections import Counter

from agent.phase21 import Op21

ALPHA27 = 2.5                    # 1/s: the barrier is crossed when a contact is less than 1/alpha = 0.4 s away
MARGE27 = 12.                    # gap (0-999 grid) that already counts as a contact
VITESSE27 = 180.                 # speed (grid units per second) the player is given until its own is measured
HORIZON27 = .4                   # seconds over which an escape is compared
BORD27 = 25.                     # the escape does not push the player closer than this to an edge
CONTACT27 = 1.6                  # at a failure, things within this many contact distances were on the player
RECUL_S27 = 1.2                  # seconds before a scene break in which those things are looked for
CONFIRME_S27 = 40.               # a break is a failure when the coach says so within this many seconds
FLECHES27 = {(-1, 0): "ArrowLeft", (1, 0): "ArrowRight", (0, -1): "ArrowUp", (0, 1): "ArrowDown"}
LETTRES27 = {(-1, 0): "a", (1, 0): "d", (0, -1): "w", (0, 1): "s"}
MOUVEMENT27 = frozenset((*FLECHES27.values(), *LETTRES27.values()))
SENS27 = {touche: sens for table in (FLECHES27, LETTRES27) for sens, touche in table.items()}
ESCAPES27 = tuple((dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1))


def rayon27(w, h):
    return .5*max(float(w), float(h))


def ecart27(moi, chose, marge=MARGE27):
    """(h, closing speed, unit vector from the player to the thing): the barrier's two terms. `moi` and
    `chose` are (x, y, vx, vy, w, h) on the 0-999 grid, speeds per second."""
    dx, dy = chose[0]-moi[0], chose[1]-moi[1]
    d = math.hypot(dx, dy)
    if d < 1e-6:
        return -marge, 0., (0., 0.)
    ux, uy = dx/d, dy/d
    rapproche = -((chose[2]-moi[2])*ux+(chose[3]-moi[3])*uy)
    return d-rayon27(moi[4], moi[5])-rayon27(chose[4], chose[5])-marge, rapproche, (ux, uy)


def alarmes27(moi, choses, alpha=ALPHA27, marge=MARGE27):
    """The things whose barrier is crossed, the most pressing first: [(seconds to contact, index)]."""
    sorties = []
    for k, chose in enumerate(choses):
        h, rapproche, _ = ecart27(moi, chose, marge)
        if h <= 0. or rapproche > alpha*h:
            sorties.append((0. if h <= 0. else h/rapproche, k))
    return sorted(sorties)


def reste27(moi, sens, choses, vitesse=VITESSE27, horizon=HORIZON27):
    """The smallest gap met over `horizon` seconds when the player goes the way `sens` at `vitesse` and the
    things go on as they go. Looked at four times on the way: two paths that cross are a contact even when
    their ends are far apart."""
    norme = math.hypot(*sens) or 1.
    pire = math.inf
    for k in range(1, 5):
        tau = horizon*k/4.
        ici = (moi[0]+vitesse*tau*sens[0]/norme, moi[1]+vitesse*tau*sens[1]/norme, 0., 0., moi[4], moi[5])
        pire = min(pire, min(ecart27(ici, (c[0]+c[2]*tau, c[1]+c[3]*tau, c[2], c[3], c[4], c[5]))[0] for c in choses))
    return pire


def fuite27(moi, choses, vitesse=VITESSE27, horizon=HORIZON27):
    """The direction (dx, dy in -1, 0, 1) that keeps the largest gap over `horizon` seconds, the things
    going on as they go; (gap it keeps, direction)."""
    meilleur = None
    for dx, dy in ESCAPES27:
        norme = math.hypot(dx, dy) or 1.
        x, y = moi[0]+vitesse*horizon*dx/norme, moi[1]+vitesse*horizon*dy/norme
        if not (BORD27 <= x <= 999-BORD27 and BORD27 <= y <= 999-BORD27) and (dx, dy) != (0, 0):
            continue
        reste = reste27(moi, (dx, dy), choses, vitesse, horizon)
        if meilleur is None or reste > meilleur[0]+1e-6:
            meilleur = (reste, (dx, dy))
    return meilleur


def sens_ops27(ops):
    """((dx, dy) the last hold of a program pushes toward, the key family it uses, the index of that hold)."""
    for i in range(len(ops)-1, -1, -1):
        if ops[i].nom == "tenir":
            dx = dy = 0
            lettres = False
            for touche in ops[i].touches:
                if touche in SENS27:
                    dx, dy = dx+SENS27[touche][0], dy+SENS27[touche][1]
                    lettres |= touche in LETTRES27.values()
            return (max(-1, min(1, dx)), max(-1, min(1, dy))), lettres, i
    return (0, 0), False, None


def _ligne27(etat, k):
    c = etat["choses"][k]
    return (float(c[0]), float(c[1]), float(c[8]), float(c[9]), float(c[2]), float(c[3]))


class Bouclier27:
    def __init__(self, alpha=ALPHA27):
        self.alpha = alpha
        self.dangers = Counter()                             # coarse colour -> failures it was on the player at
        self.candidat = None                                 # (time of a scene break, colours on the player then)
        self.vitesse, self.lettres = VITESSE27, False
        self.compte = Counter()

    @staticmethod
    def couleur(chose):
        return tuple(int(v) >> 5 for v in chose[5:8])

    # ---- learning what kills: only from a failure the coach confirmed ----
    def rupture(self, suivi, t):
        """A scene break: remember what was on the player in the views just before it."""
        dessus = Counter()
        for quand, etat in suivi.historique:
            if t-quand > RECUL_S27 or etat.get("moi") is None:
                continue
            moi = _ligne27(etat, etat["moi"])
            for k, c in enumerate(etat["choses"]):
                if k != etat["moi"] and not c[10]:
                    h, _, _ = ecart27(moi, _ligne27(etat, k), 0.)
                    contact = rayon27(moi[4], moi[5])+rayon27(c[2], c[3])
                    if h <= (CONTACT27-1.)*contact:
                        dessus[self.couleur(c)] += 1
        self.candidat = (t, dessus) if dessus else None
        self.compte["ruptures_vues"] += 1

    def confirmer(self, t):
        """The coach read a failure: the things that were on the player at the last break killed it."""
        if self.candidat is None or not 0. <= t-self.candidat[0] <= CONFIRME_S27:
            return False
        for couleur in self.candidat[1]:
            self.dangers[couleur] += 1
        self.candidat = None
        self.compte["dangers_appris"] += 1
        return True

    # ---- the veto ----
    def menaces(self, etat):
        """(player, dangerous things) of a tracker state, or None when the shield has nothing to say."""
        if etat.get("moi") is None or not self.dangers:
            return None
        moi = _ligne27(etat, etat["moi"])
        choses = [_ligne27(etat, k) for k, c in enumerate(etat["choses"])
                  if k != etat["moi"] and not c[10] and self.couleur(c) in self.dangers]
        return (moi, choses) if choses else None

    def filtrer(self, ops, suivi, t):
        """`ops` itself when the command may play; else a new program whose movement is the escape."""
        if not suivi.historique:
            return ops
        vue = self.menaces(suivi.historique[-1][1])
        if vue is None:
            return ops
        moi, choses = vue
        allure = math.hypot(moi[2], moi[3])
        if allure >= 40.:
            self.vitesse = .8*self.vitesse+.2*allure
        self.compte["examens"] += 1
        if not alarmes27(moi, choses, self.alpha):
            return ops
        self.compte["alarmes"] += 1
        voulu, lettres, i = sens_ops27(ops)
        self.lettres = lettres or (self.lettres and i is None)
        sortie = fuite27(moi, choses, self.vitesse)
        if sortie is None:
            return ops
        reste, sens = sortie
        garde = reste27(moi, voulu, choses, self.vitesse)
        if garde >= 0. or garde >= reste-1.:                 # what the command does is as safe as anything
            return ops
        table = LETTRES27 if self.lettres else FLECHES27
        touches = [table[(sens[0], 0)]] if sens[0] else []
        touches += [table[(0, sens[1])]] if sens[1] else []
        ancien = ops[i] if i is not None else None
        autres = tuple(k for k in (ancien.touches if ancien else ()) if k not in MOUVEMENT27)
        self.compte["vetos"] += 1
        if not touches and not autres and not (ancien and ancien.boutons):
            return [Op21("attendre", ms=int(HORIZON27*1000))]
        return [Op21("tenir", ancien.xy if ancien else None, touches=(*touches, *autres),
                     boutons=ancien.boutons if ancien else (), ms=int(HORIZON27*1000))]

    def bilan(self):
        return {"compte": dict(self.compte), "dangers": len(self.dangers), "vitesse": round(self.vitesse, 1)}


# ---- the offline replay gate: what the barrier would have said on recorded play ----

def rejouer27(fenetres, calmes, alpha=ALPHA27, avance=(1, 4)):
    """Replay the barrier on recorded sequences of (player, things) states sampled at the decision rate.

    `fenetres`: the sequences that end at a death, their last state being the one the death was read on. A
    death counts as caught when the barrier is crossed between `avance[1]` and `avance[0]` decisions before
    that state: early enough for one command to change the outcome, late enough to be about that death.
    `calmes`: states after which the player lived five
    more seconds; the share of them where the barrier is crossed is the false trigger rate. Among those,
    the ones whose true contact was further than 1/alpha seconds away are counted apart: by construction
    there are none, and the count proves the code keeps its own inequality."""
    prises = sans_joueur = 0
    for fenetre in fenetres:
        connus = [e for e in fenetre if e is not None]
        if len(connus) < 2:
            sans_joueur += 1
            continue
        tranche = fenetre[-avance[1]:-avance[0]] if avance[0] else fenetre[-avance[1]:]
        prises += any(e is not None and e[1] and alarmes27(e[0], e[1], alpha) for e in tranche)
    faux = loin = examines = 0
    for etat in calmes:
        if etat is None or not etat[1]:
            continue
        examines += 1
        alarmes = alarmes27(etat[0], etat[1], alpha)
        faux += bool(alarmes)
        loin += any(ttc > 1./alpha+1e-9 for ttc, _ in alarmes)
    n = len(fenetres)
    return {"morts": n, "morts_sans_joueur": sans_joueur, "morts_prises": prises,
            "part_prises": prises/n if n else None, "calmes": examines, "faux": faux,
            "part_faux": faux/examines if examines else None, "alarmes_au_dela_de_0_4_s": loin}
