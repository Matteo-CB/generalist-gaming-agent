"""Contrat d'execution API 1.3, verification JSON stricte et mise a l'echelle."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any

try:
    from gga.protocol import (  # type: ignore[import-not-found]
        API_VERSION,
        MAX_HOLD_MS,
        MAX_KEYS,
        MAX_STEPS,
        Action,
        Observation,
        ToolSpec,
    )
except ImportError:
    API_VERSION = "1.3"
    MAX_HOLD_MS = 10_000
    MAX_KEYS = 8
    MAX_STEPS = 200

    @dataclass(slots=True)
    class Observation:
        image: bytes
        elapsed_s: float
        info: dict[str, Any] = field(default_factory=dict)
        frames: list[tuple[float, bytes]] = field(default_factory=list)
        held: dict[str, Any] = field(default_factory=dict)
        program_left_s: float = 0.0
        last_action: dict[str, Any] = field(default_factory=dict)
        frame: int | None = None
        program: list[dict[str, Any]] = field(default_factory=list)
        history: list[tuple[float, bytes]] = field(default_factory=list)

    @dataclass(slots=True)
    class Action:
        tool: str
        params: dict[str, Any] = field(default_factory=dict)
        meta: dict[str, Any] = field(default_factory=dict)

    @dataclass(slots=True)
    class ToolSpec:
        name: str
        description: str
        parameters: dict[str, Any]


OUTILS_VALIDES = frozenset(
    {
        "click",
        "move",
        "drag",
        "scroll",
        "press_key",
        "hold_keys",
        "key_down",
        "key_up",
        "wait",
        "sequence",
        "skip",
    }
)


def verifier_cles_chaine(valeur: Any, contexte: str = "Action") -> None:
    """Refuse toute cle non-chaine dans les structures envoyees au relais gRPC."""
    if isinstance(valeur, dict):
        for cle, element in valeur.items():
            if not isinstance(cle, str):
                raise TypeError(
                    f"{contexte} contient une cle non-chaine {cle!r} "
                    f"({type(cle).__name__}); toutes les cles doivent etre str"
                )
            verifier_cles_chaine(element, f"{contexte}[{cle!r}]")
    elif isinstance(valeur, (list, tuple)):
        for index, element in enumerate(valeur):
            verifier_cles_chaine(element, f"{contexte}[{index}]")


def _borner_coord(valeur: Any, taille_grille: int = 1000) -> int:
    return min(max(int(valeur), 0), taille_grille - 1)


def grille_vers_pixels(
    params: dict[str, Any], largeur: int, hauteur: int
) -> dict[str, Any]:
    """Convertit des coordonnees normalisees 0..999 vers les pixels de l'ecran."""
    sortie = copy.deepcopy(params)
    max_x = max(int(largeur) - 1, 0)
    max_y = max(int(hauteur) - 1, 0)
    cibles = [sortie]
    if isinstance(sortie.get("steps"), list):
        cibles.extend(e for e in sortie["steps"] if isinstance(e, dict))
    for cible in cibles:
        if "x" in cible and cible["x"] is not None:
            cible["x"] = _borner_coord(cible["x"]) * max_x // 999
        if "y" in cible and cible["y"] is not None:
            cible["y"] = _borner_coord(cible["y"]) * max_y // 999
        if "x2" in cible and cible["x2"] is not None:
            cible["x2"] = _borner_coord(cible["x2"]) * max_x // 999
        if "y2" in cible and cible["y2"] is not None:
            cible["y2"] = _borner_coord(cible["y2"]) * max_y // 999
    return sortie


def _borner_pixels(params: dict[str, Any], largeur: int, hauteur: int) -> None:
    max_x = max(int(largeur) - 1, 0)
    max_y = max(int(hauteur) - 1, 0)
    cibles = [params]
    if isinstance(params.get("steps"), list):
        cibles.extend(e for e in params["steps"] if isinstance(e, dict))
    for cible in cibles:
        for cle_x in ("x", "x2"):
            if cle_x in cible and cible[cle_x] is not None:
                cible[cle_x] = min(max(int(cible[cle_x]), 0), max_x)
        for cle_y in ("y", "y2"):
            if cle_y in cible and cible[cle_y] is not None:
                cible[cle_y] = min(max(int(cible[cle_y]), 0), max_y)


def securiser_action(
    action: Any,
    largeur: int | None = None,
    hauteur: int | None = None,
) -> Action:
    """Valide une action selon le contrat API 1.3 et replie vers skip en cas d'erreur."""
    try:
        outil = str(action.tool)
        if outil not in OUTILS_VALIDES:
            raise ValueError(f"outil inconnu: {outil!r}")
        params = copy.deepcopy(getattr(action, "params", {}))
        meta_brute = getattr(action, "meta", None)
        meta = {} if meta_brute is None else copy.deepcopy(meta_brute)
        if not isinstance(params, dict) or not isinstance(meta, dict):
            raise TypeError("Action.params et Action.meta doivent etre des dict")
        verifier_cles_chaine(params, "Action.params")
        verifier_cles_chaine(meta, "Action.meta")
        if largeur is not None and hauteur is not None:
            _borner_pixels(params, largeur, hauteur)
        normalise = json.loads(
            json.dumps(
                {"tool": outil, "params": params, "meta": meta},
                allow_nan=False,
            )
        )
        return Action(
            tool=normalise["tool"],
            params=normalise["params"],
            meta=normalise["meta"],
        )
    except Exception as exc:
        return Action("skip", {}, {"repli": "invalide", "raison": str(exc)[:120]})
