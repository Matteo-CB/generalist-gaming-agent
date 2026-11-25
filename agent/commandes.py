"""Interprète les commandes explicites indépendamment de la politique."""

from __future__ import annotations

import re
from dataclasses import dataclass

from agent.protocole import Action


VECTEURS = {
    "ArrowLeft": (-1, 0), "ArrowRight": (1, 0), "ArrowUp": (0, -1), "ArrowDown": (0, 1),
    "a": (-1, 0), "d": (1, 0), "w": (0, -1), "s": (0, 1),
}
FLECHES = tuple(VECTEURS)[:4]
PATRON_HORIZONTAL = r"\bleft\s*(?:,|and|or|/)\s*right\s+arrow(?:s|\s+keys?)?\b|\barrow\s+left\s*/\s*right\b"
PATRON_VERTICAL = r"\bup\s*(?:,|and|or|/)\s*down\s+arrow(?:s|\s+keys?)?\b|\barrow\s+up\s*/\s*down\b"


@dataclass(frozen=True)
class ProfilCommandes:
    directions: tuple[str, ...]
    exclues: frozenset[str]
    saut: str | None
    interaction: str | None
    tir: str | None
    souris: bool

    def filtrer(self, action: Action, outils: set[str]) -> Action:
        params = action.params
        if action.tool in {"press_key", "key_down", "key_up"}:
            interdite = params.get("key") in self.exclues
        elif action.tool == "hold_keys":
            interdite = any(c in self.exclues for c in params.get("keys", ()))
        elif action.tool == "sequence":
            interdite = any(
                c in self.exclues for etape in params.get("steps", ()) for c in etape.get("keys", ())
            )
        else:
            interdite = False
        if action.tool in outils and not interdite:
            return action
        meta = {**action.meta, "commande_ecartee": action.tool, "phase": "commande_repli"}
        if "wait" in outils:
            return Action("wait", {"duration_ms": 160}, meta)
        return Action("skip", {}, meta)


def lire_commandes(texte: str) -> ProfilCommandes:
    texte = texte.casefold()
    horizontal = bool(re.search(PATRON_HORIZONTAL, texte))
    vertical = bool(re.search(PATRON_VERTICAL, texte))
    wasd = bool(re.search(r"\bwasd\b|\bw\s*,\s*a\s*,\s*s\s*,\s*d\b", texte))
    ad = bool(re.search(r"\ba\s*(?:and|or|/)\s*d\b", texte))
    explicites = set()
    for i, direction in enumerate(("left", "right", "up", "down")):
        if re.search(rf"\b{direction}\s+arrow\b|\barrow\s*{direction}\b", texte):
            explicites.add(FLECHES[i])
    if horizontal:
        explicites.update(FLECHES[:2])
    if vertical:
        explicites.update(FLECHES[2:])
    if re.search(r"\barrow keys\b|\bthe arrows\b", texte) and not (horizontal or vertical):
        explicites.update(FLECHES)
    axes_explicites = horizontal or vertical or ad and not wasd
    liste = [t for t in FLECHES if t in explicites]
    liste.extend(("a", "d", "w", "s") if wasd else ("a", "d") if ad else ())
    def touche(mots):
        format_touche = r"(space(?:bar)?|enter|shift|ctrl|[a-z])"
        for mot in mots:
            correspondance = re.search(rf"\b{format_touche}\s+(?:to|for|key to)\s+{mot}\b", texte)
            if correspondance:
                cle = correspondance[1]
                return {"space": "Space", "spacebar": "Space", "enter": "Enter",
                        "shift": "Shift", "ctrl": "Control"}.get(cle, cle)
        return None

    saut, interaction, tir = touche(("jump", "hop")), touche(("interact", "use", "pick up")), touche(("shoot", "fire", "attack"))
    conserves = set(liste) | {saut, interaction, tir}
    exclues = frozenset(t for t in VECTEURS if axes_explicites and t not in conserves)
    souris = bool(re.search(r"\bmouse\b|\bclick\b|\bdrag\b", texte))
    return ProfilCommandes(tuple(liste), exclues, saut, interaction, tir, souris)
