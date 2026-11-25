"""Frontières informatives, indices spatiaux et programmes à transitions persistantes."""

from __future__ import annotations

from collections import Counter, deque

from agent.arbitrage_experts import Arbitre, Proposition
from agent.competences_visuelles import (
    ACTIONS, CONDITIONS, NORD_EST_SUD_OUEST, RAMASSABLE, REFERENCE, TRAVERSABLE, AgentCompetences, ajouter,
)


FEUILLES = ACTIONS | {"frontiere", "paire", "abri"}
GARDES = CONDITIONS | {"passage_ouvert", "paire_identifiee"}
PHASES = ("priorite", "si", "seuil_visites", "engager", "phase")


def compiler(arbre):
    plafond = 32

    def lire(n, profondeur):
        nonlocal plafond
        plafond -= 1
        if plafond < 0 or profondeur > 6:
            raise ValueError("Le programme dépasse son budget de structure.")
        if type(n) is str and n in FEUILLES:
            return n
        if type(n) is not list or not n or type(n[0]) is not str:
            raise ValueError("Nœud inconnu.")
        op = n[0]
        if op == "priorite" and 2 <= len(n) <= 10:
            return (op, *(lire(v, profondeur + 1) for v in n[1:]))
        if op in ("si", "phase") and len(n) == 4 and type(n[1]) is str and n[1] in GARDES:
            return op, n[1], lire(n[2], profondeur + 1), lire(n[3], profondeur + 1)
        if op in ("engager", "seuil_visites") and len(n) == 4 and type(n[1]) is int and 1 <= n[1] <= 8:
            return op, n[1], lire(n[2], profondeur + 1), lire(n[3], profondeur + 1)
        raise ValueError("Structure de politique non autorisée.")

    return lire(arbre, 0)


def proche(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class AgentSpatial(AgentCompetences):
    def __init__(self, arbre, *, frontiere=True, indice=True, experts=False):
        super().__init__(REFERENCE)
        self.arbre = compiler(arbre)
        self.frontiere_active, self.indice_actif = frontiere, indice
        self.arbitre = Arbitre(range(6)) if experts else None
        self.etapes = {}
        self.action_compteur = 0
        self.diagnostics = Counter()
        self.paires = ()

    def _observer(self, vue):
        attente = self.suspension
        super()._observer(vue)
        if attente:
            pos, ancienne, a = attente
            if self.carte.get(pos, ancienne) == ancienne:
                self.diagnostics[f"interaction_sans_effet_{a}"] += 1
        if self.indice_actif and self.sous_but == "paire":
            vues = {p: t for p, t in self.carte.items() if t[0] in RAMASSABLE}
            couleurs = Counter(vues.values())
            self.paires = tuple(p for p, t in vues.items() if couleurs[t] >= 2 and len(couleurs) >= 2)

    def _candidats(self, max_orientations=360):
        file = deque([(self.etat, None, 0)])
        vus = {self.etat}
        for _ in range(max_orientations):
            if not file:
                return
            etat, premier, profondeur = file.popleft()
            yield etat, premier, profondeur
            y, x, d = etat
            devant = ajouter(etat)
            voisins = [(1, (y, x, (d + 1) % 4)), (2, (y, x, (d - 1) % 4))]
            if self.carte.get(devant, ("inconnu", 0))[0] in TRAVERSABLE:
                voisins.insert(0, (0, (*devant, d)))
            for action, suivant in voisins:
                if suivant not in vus:
                    vus.add(suivant)
                    file.append((suivant, action if premier is None else premier, profondeur + 1))

    def _frontiere(self):
        pose_max = None
        meilleur = 0.
        for etat, premier, distance in self._candidats():
            if premier is None or self.vues[etat]:
                continue
            y, x, d = etat
            fy, fx = NORD_EST_SUD_OUEST[d]
            ry, rx = NORD_EST_SUD_OUEST[(d + 1) % 4]
            gain = 0
            for cote in (-1, 0, 1):
                for a in (1, 2, 3):
                    p = y + fy * a + ry * cote, x + fx * a + rx * cote
                    tile = self.carte.get(p)
                    if tile is None:
                        gain += 1
                    elif tile[0] in ("mur", "fermee", "verrouillee"):
                        break
            note = (gain + .40) / (1 + distance + self.visites[(y, x)] * .2)
            if note > meilleur:
                meilleur, pose_max = note, premier
        if pose_max is not None:
            self.diagnostics["actions_frontiere"] += 1
        return pose_max

    def _pairer(self):
        if self.sous_but != "paire" or not self.paires:
            return None
        differentes = [p for p, t in self.carte.items() if t[0] in RAMASSABLE and p not in self.paires]
        if not differentes:
            return None
        ancre = min(self.paires, key=lambda p: min(proche(p, q) for q in differentes))
        acces = {p for p in self._cibles(TRAVERSABLE) if proche(p, ancre) == 1}
        return self._atteindre(acces)

    def _outil(self, nom):
        if nom == "paire":
            return self._pairer()
        if nom == "abri":
            if self.poche[0] == "vide":
                return None
            centres = self._cibles({"fermee", "verrouillee", "ouverte", "cle"})
            libres = {
                p for p in self._cibles({"sol"}) if all(proche(p, q) >= 2 for q in centres)
                and sum((p[0] + y, p[1] + x) in self.carte and self.carte[p[0] + y, p[1] + x][0] in TRAVERSABLE
                        for y, x in NORD_EST_SUD_OUEST) >= 2
            }
            action = self._atteindre(libres, action=4)
            return action if action is not None else super()._outil("deposer")
        if nom in ("frontiere", "explorer") and self.frontiere_active:
            choix = self._frontiere()
            if choix is not None:
                return choix
        return super()._outil("explorer" if nom == "frontiere" else nom)

    def _condition(self, condition):
        if condition == "paire_identifiee":
            return bool(self.paires)
        if condition == "passage_ouvert":
            return bool(self._cibles({"ouverte"}))
        if condition == "mains_libres":
            return self.poche[0] == "vide"
        if condition == "bloque":
            return self.echecs >= 2
        return {"but_visible": bool(self._cibles({"but"})),
                "porte_visible": bool(self._cibles({"fermee", "verrouillee"})),
                "objet_visible": bool(self._cibles(RAMASSABLE if self.sous_but == "ramasser" else {self.sous_but})),
                "competence": bool(self.savoirs)}[condition]

    def _evaluer(self, n, chemin):
        if isinstance(n, str):
            return self._outil(n)
        op = n[0]
        if op == "priorite":
            for i, enfant in enumerate(n[1:]):
                if (action := self._evaluer(enfant, chemin + (i,))) is not None:
                    return action
            return None
        if op == "seuil_visites":
            index = 2 if self.visites[self.etat[:2]] >= n[1] else 3
        elif op == "si":
            index = 2 if self._condition(n[1]) else 3
        elif op == "phase":
            verrou = self.etapes.get(chemin, False) or self._condition(n[1])
            self.etapes[chemin] = verrou
            index = 3 if verrou else 2
        else:
            expire = self.etapes.setdefault(chemin, self.action_compteur + n[1])
            index = 2 if self.action_compteur < expire else 3
        choix = self._evaluer(n[index], chemin + (index,))
        if op == "engager" and choix is None and index == 2:
            self.etapes[chemin] = self.action_compteur
            return self._evaluer(n[3], chemin + (3,))
        return choix

    def _executer(self, n):
        self.action_compteur += 1
        plan = self._evaluer(n, ())
        if self.arbitre is None:
            return plan
        frame = self.action_compteur
        candidats = [Proposition("reflexe", 1, .10, frame, 0)]
        if plan is not None:
            candidats.append(Proposition("planification", plan, .64, frame, 0))
        if (pas := self._pairer()) is not None:
            candidats.append(Proposition("memoire", pas, .91, frame, 0))
        if (pas := self._outil("acquis")) is not None and plan is None:
            candidats.append(Proposition("competence", pas, .72, frame, 0))
        choix = self.arbitre.choisir(candidats, frame)
        self.diagnostics[f"expert_{choix.expert}"] += 1
        return choix.action
