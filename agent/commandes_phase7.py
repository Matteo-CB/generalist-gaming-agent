"""Interprétation des capacités et masquage des commandes avant le choix."""
from __future__ import annotations

import re
from dataclasses import dataclass

from agent.commandes import ProfilCommandes, VECTEURS, lire_commandes
from agent.protocole import Action

TOUCHES_NOMMEES = {
    "space": "Space", "spacebar": "Space", "enter": "Enter", "return": "Enter",
    "escape": "Escape", "esc": "Escape", "shift": "Shift", "ctrl": "Control",
    "control": "Control", "tab": "Tab",
    **{("arrow" + d): "Arrow" + d.title() for d in ("left", "right", "up", "down")},
}
OUTILS_SOURIS = frozenset({"click", "move", "drag", "scroll"})
PAT_TOUCHE = r"(?:arrow\s*(?:left|right|up|down)|space(?:bar)?|enter|return|esc(?:ape)?|shift|ctrl|control|tab|[a-z0-9])"
PAT_DECLARATION = re.compile(rf"\b({PAT_TOUCHE}(?:\s*/\s*{PAT_TOUCHE})*)\s*:\s*([^\n]+)", re.I)
PAT_DIRECT = re.compile(rf"\b(?:press\s+|tap\s+|use\s+)?({PAT_TOUCHE})\s+(?:to|for)\s+"
                        r"(jump|hop|flap|attack|shoot|fire|interact|use|pick\s+up|duck|descend|start)\b", re.I)


def canonique_commande(texte):
    nom = "".join(texte.casefold().split())
    if nom in TOUCHES_NOMMEES:
        return TOUCHES_NOMMEES[nom]
    return nom if len(nom) == 1 and nom.isascii() and nom.isalnum() else None


@dataclass(frozen=True)
class CommandesPhase7(ProfilCommandes):
    touches: tuple[str, ...]
    fermees: bool
    souris_action: str | None

    def permet(self, touche):
        return touche not in self.exclues and (not self.fermees or touche in self.touches)

    def verifier(self, action, outils):
        if action is None or action.tool not in outils:
            return False
        params = action.params
        if action.tool in {"press_key", "key_down", "key_up"}:
            return isinstance(params.get("key"), str) and self.permet(params["key"])
        if action.tool == "hold_keys":
            return bool(params.get("keys")) and all(self.permet(t) for t in params["keys"])
        if action.tool == "sequence":
            return all(all(self.permet(t) for t in e.get("keys", ())) and
                       (self.souris or not self.fermees or not e.get("buttons"))
                       for e in params.get("steps", ()))
        return action.tool not in OUTILS_SOURIS or self.souris or not self.fermees

    def action(self, touches, outils, *, duree=160, phase):
        if not touches or not all(self.permet(t) for t in touches):
            return None
        if len(touches) > 1 and "hold_keys" in outils:
            return Action("hold_keys", {"keys": list(touches), "duration_ms": duree}, {"phase": phase})
        if len(touches) > 1 and "sequence" in outils:
            return Action("sequence", {"steps": [{"keys": list(touches), "duration_ms": duree}]}, {"phase": phase})
        if "press_key" in outils:
            return Action("press_key", {"key": touches[0], "hold_ms": duree}, {"phase": phase})
        if "hold_keys" in outils:
            return Action("hold_keys", {"keys": [touches[0]], "duration_ms": duree}, {"phase": phase})
        return None


def capacites_publiques(texte):
    base = lire_commandes(texte)
    candidats = dict.fromkeys((*base.directions, *(x for x in (base.saut, base.interaction, base.tir) if x)))
    roles = {"saut": base.saut, "interaction": base.interaction, "tir": base.tir}
    referentiel = {
        "saut": r"\b(?:jump|hop|flap)\b", "interaction": r"\b(?:interact|use|pick up|activate)\b",
        "tir": r"\b(?:attack|shoot|fire|strike|melee)\b",
    }
    for m in (*PAT_DECLARATION.finditer(texte), *PAT_DIRECT.finditer(texte)):
        touches = tuple(c for n in m[1].split("/") if (c := canonique_commande(n)))
        if not touches:
            continue
        candidats.update(dict.fromkeys(touches))
        for role, motif in referentiel.items():
            if re.search(motif, m[2], re.I):
                roles[role] = roles[role] or touches[0]
    fermees = bool(candidats) and bool(re.search(r"\bonly legal actions\b|\bliste exhaustive\b", texte, re.I))
    directions = tuple(k for k in candidats if k in VECTEURS)
    exclues = base.exclues | (VECTEURS.keys() - candidats.keys()) if fermees else base.exclues
    souris_action = ("maintien" if re.search(r"hold (?:the )?left mouse|maintenir.*souris", texte, re.I)
                     else "clic" if re.search(r"\bclick\b|\bcliquer\b", texte, re.I) else None)
    return CommandesPhase7(directions, frozenset(exclues), roles["saut"], roles["interaction"], roles["tir"],
                           base.souris, tuple(candidats), fermees, souris_action)
