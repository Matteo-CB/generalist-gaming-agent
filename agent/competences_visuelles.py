"""Programmes conditionnels bornés, carte épisodique et acquisition de réflexes."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Any

Cellule = tuple[int, int]
Direction = tuple[int, int, int]
Tuile = tuple[str, int]

NORD_EST_SUD_OUEST = ((-1, 0), (0, 1), (1, 0), (0, -1))
TRAVERSABLE = {"sol", "but", "ouverte"}
RAMASSABLE = {"balle", "carre", "pyramide", "etoile", "hexagone"}
ACTIONS = frozenset({"but", "objet", "cle", "porte", "acquis", "obstacle", "deposer", "explorer", "tourner"})
CONDITIONS = frozenset({"mains_libres", "porte_visible", "but_visible", "objet_visible", "bloque", "competence"})
REFERENCE = ["priorite", "but", "objet", "cle", "porte", "explorer"]


def compiler(arbre: Any) -> tuple | str:
    """Transforme du JSON validé en arbre immuable sans code arbitraire."""
    reste = 32

    def valider(n, profondeur):
        nonlocal reste
        reste -= 1
        if reste < 0 or profondeur > 6:
            raise ValueError("Arbre de politique trop grand.")
        if type(n) is str and n in ACTIONS:
            return n
        if type(n) is not list or not n:
            raise ValueError("Nœud de politique hors du vocabulaire.")
        if n[0] == "priorite" and 2 <= len(n) <= 9:
            return ("priorite", *(valider(f, profondeur + 1) for f in n[1:]))
        if (n[0] == "si" and len(n) in (3, 4) and type(n[1]) is str and n[1] in CONDITIONS):
            return ("si", n[1], *(valider(f, profondeur + 1) for f in n[2:]))
        if n[0] == "seuil_visites" and len(n) == 4 and type(n[1]) is int and 1 <= n[1] <= 8:
            return ("seuil_visites", n[1], valider(n[2], profondeur + 1), valider(n[3], profondeur + 1))
        raise ValueError("Instruction conditionnelle invalide.")

    return valider(arbre, 0)


@dataclass(frozen=True)
class Vue:
    grille: tuple[tuple[Tuile, ...], ...]
    objectif: str


def ajouter(etat: Direction) -> Cellule:
    y, x, orientation = etat
    dy, dx = NORD_EST_SUD_OUEST[orientation]
    return y + dy, x + dx


class AgentCompetences:
    """Planifie sur la carte observée et apprend les effets locaux confirmés."""

    def __init__(self, arbre, *, memoire=True, apprentissage=True):
        self.arbre = compiler(arbre)
        self.memoire = memoire
        self.apprentissage = apprentissage
        self.etat: Direction = (0, 0, 0)
        self.carte: dict[Cellule, Tuile] = {}
        self.visites: Counter[Cellule] = Counter()
        self.vues: Counter[Direction] = Counter()
        self.essais: Counter[tuple[Cellule, str, int]] = Counter()
        self.savoirs: dict[str, int] = {}
        self.suspension: tuple[Cellule, Tuile, int] | None = None
        self.poche: Tuile = ("vide", 0)
        self.sous_but = "but"
        self.echecs = 0
        self.apprentissages = 0

    def _observer(self, vue: Vue) -> None:
        self.sous_but = vue.objectif
        if not self.memoire:
            self.carte.clear()
        hauteur, largeur = len(vue.grille), len(vue.grille[0])
        y, x, orientation = self.etat
        fy, fx = NORD_EST_SUD_OUEST[orientation]
        ry, rx = NORD_EST_SUD_OUEST[(orientation + 1) % 4]
        for ligne, tuiles in enumerate(vue.grille):
            for col, tuile in enumerate(tuiles):
                if tuile[0] in ("vide", "inconnu") or (ligne == hauteur - 1 and col == largeur // 2):
                    continue
                avant, cote = hauteur - 1 - ligne, col - largeur // 2
                self.carte[y + avant * fy + cote * ry, x + avant * fx + cote * rx] = tuile
        self.carte.setdefault((y, x), ("sol", 0))
        if self.suspension:
            position, ancienne, action = self.suspension
            actuelle = self.carte.get(position, ancienne)
            if actuelle != ancienne:
                if action == 3 and ancienne[0] in RAMASSABLE | {"cle"} and actuelle[0] == "sol":
                    self.poche = ancienne
                if action == 4 and actuelle == self.poche:
                    self.poche = ("vide", 0)
                if self.apprentissage and action in (3, 5) and ancienne[0] not in self.savoirs:
                    self.savoirs[ancienne[0]] = action
                    self.apprentissages += 1
                self.echecs = 0
            else:
                self.essais[position, ancienne[0], action] += 1
                self.echecs += 1
                if self.essais[position, ancienne[0], action] >= 2 and self.savoirs.get(ancienne[0]) == action:
                    del self.savoirs[ancienne[0]]
            self.suspension = None

    def _atteindre(self, cibles: set, *, action=None, regard=False) -> int | None:
        if not cibles:
            return None
        file = deque([(self.etat, None)])
        vus = {self.etat}
        while file and len(vus) <= 768:
            etat, premier = file.popleft()
            y, x, orientation = etat
            devant = ajouter(etat)
            if action is None and (etat if regard else (y, x)) in cibles:
                return premier
            if action is not None and devant in cibles:
                tuile = self.carte[devant][0]
                if self.essais[devant, tuile, action] < 2:
                    return action if premier is None else premier
            voisins = [(1, (y, x, (orientation + 1) % 4)), (2, (y, x, (orientation - 1) % 4))]
            if self.carte.get(devant, ("inconnu", 0))[0] in TRAVERSABLE:
                voisins.insert(0, (0, (*devant, orientation)))
            for pas, voisin in voisins:
                if voisin not in vus:
                    vus.add(voisin)
                    file.append((voisin, pas if premier is None else premier))
        return None

    def _cibles(self, types):
        return {p for p, (n, _) in self.carte.items() if n in types}

    def _outil(self, nom) -> int | None:
        devant = ajouter(self.etat)
        type_devant = self.carte.get(devant, ("inconnu", 0))[0]
        if nom == "but" and self.sous_but == "but":
            return self._atteindre(self._cibles({"but"}))
        if nom == "objet" and self.sous_but != "but" and self.poche[0] == "vide":
            types = RAMASSABLE if self.sous_but == "ramasser" else {self.sous_but}
            return self._atteindre(self._cibles(types), action=3)
        if nom == "cle" and self.poche[0] == "vide" and (
            self.sous_but != "ramasser" or not self._cibles({"ouverte"})
        ):
            return self._atteindre(self._cibles({"cle"}), action=3)
        if nom == "porte":
            portes = {p for p, t in self.carte.items() if t[0] == "fermee" or
                      (t[0] == "verrouillee" and self.poche == ("cle", t[1]))}
            return self._atteindre(portes, action=5)
        if nom == "acquis":
            action = self.savoirs.get(type_devant)
            if action == 5 and type_devant == "verrouillee" and self.poche != ("cle", self.carte[devant][1]):
                return None
            if action == 3 and self.poche[0] != "vide":
                return None
            if action is not None and self.essais[devant, type_devant, action] < 2:
                return action
        if nom == "obstacle" and self.poche[0] == "vide":
            points_de_passage = self._cibles({"verrouillee", "fermee", "cle"})
            obstacles = {p for p in self._cibles(RAMASSABLE) if any(
                (p[0] + dy, p[1] + dx) in points_de_passage
                for dy, dx in NORD_EST_SUD_OUEST
            )}
            return self._atteindre(obstacles, action=3)
        if nom == "deposer" and self.poche[0] != "vide":
            cle_utile = self.poche[0] == "cle" and (
                self.sous_but != "ramasser" or not self._cibles({"ouverte"})
            )
            if not cle_utile:
                libres = self._cibles({"sol"}) - {self.etat[:2]}
                return self._atteindre(libres, action=4)
        if nom == "explorer":
            current = self.etat[:2]
            cellules = self._cibles(TRAVERSABLE) - {current}
            cibles = {p for p in cellules if not self.visites[p]}
            if (pas := self._atteindre(cibles)) is not None:
                return pas
            angles = {(*p, d) for p in cellules | {current} for d in range(4) if not self.vues[*p, d]}
            if (pas := self._atteindre(angles, regard=True)) is not None:
                return pas
        if nom == "tourner":
            return 1
        return None

    def _executer(self, n) -> int | None:
        if isinstance(n, str):
            return self._outil(n)
        if n[0] == "priorite":
            return next((a for v in n[1:] if (a := self._executer(v)) is not None), None)
        if n[0] == "seuil_visites":
            return self._executer(n[2] if self.visites[self.etat[:2]] >= n[1] else n[3])
        conditions = {
            "mains_libres": self.poche[0] == "vide", "bloque": self.echecs >= 2,
            "porte_visible": bool(self._cibles({"fermee", "verrouillee"})),
            "but_visible": bool(self._cibles({"but"})),
            "objet_visible": bool(self._cibles(RAMASSABLE if self.sous_but == "ramasser" else {self.sous_but})),
            "competence": bool(self.savoirs),
        }
        return self._executer(n[2]) if conditions[n[1]] else self._executer(n[3]) if len(n) == 4 else None

    def step(self, vue: Vue) -> int:
        self._observer(vue)
        self.visites[self.etat[:2]] += 1
        self.vues[self.etat] += 1
        action = self._executer(self.arbre)
        action = 1 if action is None else action
        y, x, d = self.etat
        devant = ajouter(self.etat)
        if action == 0:
            self.etat = (*devant, d)
        elif action in (1, 2):
            self.etat = (y, x, (d + (1 if action == 1 else -1)) % 4)
        else:
            self.suspension = devant, self.carte[devant], action
        return action
