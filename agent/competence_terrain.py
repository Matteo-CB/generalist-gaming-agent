"""Langage typé et borné pour des contrôleurs exécutables sur les actions admises."""

from __future__ import annotations

import io
import json
import math
import os
from dataclasses import dataclass

from PIL import Image


SCALAIRES_TERRAIN = {
    "distance", "vitesse", "incertitude", "stagnation", "temps", "cout", "risque", "information",
}
ACTIONS_TERRAIN = {"attendre", "sonder", "sauter", "interagir", "tirer"}
EFFETS_TERRAIN = {"rapprocher", "eviter", "explorer", "interagir", "stabiliser"}


@dataclass(frozen=True)
class CompetenceTerrain:
    precondition: bool | tuple
    programme: str | tuple
    arret: bool | tuple
    repli: str | tuple
    effet: str
    risque_max: float


def compiler_terrain(source):
    if isinstance(source, str):
        if len(source) > 2400:
            raise ValueError("Texte de compétence hors budget.")
        try:
            source = json.loads(source)
        except RecursionError as e:
            raise ValueError("Programme trop profond.") from e
    if type(source) is not dict or set(source) != {"precondition", "programme", "arret", "repli", "effet", "risque_max"}:
        raise ValueError("Déclaration de compétence invalide.")
    effet, risque = source["effet"], source["risque_max"]
    if type(effet) is not str or effet not in EFFETS_TERRAIN or type(risque) not in (float, int) or not 0 <= risque <= 1:
        raise ValueError("Effet ou plafond de risque inconnu.")
    reste = 45

    def lire(n, type_attendu, profondeur=0):
        nonlocal reste
        reste -= 1
        if reste < 0 or profondeur > 6:
            raise ValueError("Programme trop grand.")
        if type_attendu == "n":
            if type(n) is str and n in SCALAIRES_TERRAIN:
                return n
            if type(n) in (int, float) and -10 <= n <= 10:
                return float(n)
        if type_attendu == "b" and type(n) is bool:
            return n
        if type_attendu == "a" and type(n) is str and n in ACTIONS_TERRAIN:
            return n
        if type(n) is not list or len(n) < 2 or type(n[0]) is not str:
            raise ValueError("Instruction inconnue.")
        op, args = n[0], n[1:]
        def suite(*types):
            return (op, *(lire(v, t, profondeur + 1) for v, t in zip(args, types, strict=True)))
        if op == "si" and len(args) == 3:
            return suite("b", type_attendu, type_attendu)
        if type_attendu == "n" and op in {"+", "-", "*", "min", "max"} and len(args) == 2:
            return suite("n", "n")
        if type_attendu == "b" and op in {"<", ">", "<="} and len(args) == 2:
            return suite("n", "n")
        if type_attendu == "b" and op in {"et", "ou"} and len(args) == 2:
            return suite("b", "b")
        if type_attendu == "a" and op == "choisir" and len(args) == 1:
            return suite("n")
        raise ValueError("Types d'instruction incompatibles.")

    return CompetenceTerrain(lire(source["precondition"], "b"), lire(source["programme"], "a"),
                             lire(source["arret"], "b"), lire(source["repli"], "a"), effet, float(risque))


def valeur_terrain(arbre, variables):
    if not isinstance(arbre, tuple):
        return variables[arbre] if isinstance(arbre, str) and arbre in SCALAIRES_TERRAIN else arbre
    op, *a = arbre
    if op == "si":
        return valeur_terrain(a[1] if valeur_terrain(a[0], variables) else a[2], variables)
    x, y = (valeur_terrain(n, variables) for n in a)
    if op in {"+", "-", "*", "min", "max"}:
        return {"+": lambda: x + y, "-": lambda: x - y, "*": lambda: x * y,
                "min": lambda: min(x, y), "max": lambda: max(x, y)}[op]()
    if op == "<":
        return x < y
    if op == ">":
        return x > y
    if op == "<=":
        return x <= y
    return (x and y) if op == "et" else (x or y)


def executer_terrain(competence, variables, commandes, sonder):
    """Énumère au plus neuf commandes déjà validées par l'interface de jeu."""
    variables = {"cout": 0., "risque": 0., "information": 0., **variables}
    arbre = (competence.repli if not valeur_terrain(competence.precondition, variables)
             else "attendre" if valeur_terrain(competence.arret, variables) else competence.programme)
    while isinstance(arbre, tuple) and arbre[0] == "si":
        _, test, oui, non = arbre
        arbre = oui if valeur_terrain(test, variables) else non
    if arbre == "sonder":
        return sonder()
    if not isinstance(arbre, tuple):
        return arbre
    choix = []
    for i, (commande, cout, risque, information) in enumerate(commandes[:9]):
        if risque <= competence.risque_max and all(map(math.isfinite, (cout, risque, information))):
            score = valeur_terrain(arbre[1], {**variables, "cout": cout, "risque": risque, "information": information})
            choix.append((score, i, commande))
    return min(choix)[2] if choix else "attendre"


def competence_mathematique():
    return compiler_terrain({
        "precondition": ["<", "incertitude", .024],
        "programme": ["choisir", ["+", "cout", ["*", .012, "risque"]]],
        "arret": ["et", ["<", "distance", .033], ["<", "vitesse", .015]],
        "repli": "sonder", "effet": "rapprocher", "risque_max": 1.,
    })


def proposer_terrain(coach, jpeg, brief, controles, contexte):
    """Synthétise un programme borné et une désignation de piste optionnelle."""
    with Image.open(io.BytesIO(jpeg)) as image:
        mini = image.convert("RGB")
    mini.thumbnail((448, 300))
    consigne = (
        "Return one JSON object only, with keys 'objectif' (observed integer id or null) and 'competence'. "
        "Design a reusable reactive controller from the tracked observations and failures. "
        "Each competence has precondition (boolean), programme (action), arret (boolean), repli (action), "
        "effet (rapprocher, eviter, explorer, interagir, stabiliser) and risque_max (number 0..1). "
        "Use lists ['si', condition, yes, no], comparisons < > <=, and numerical operations + - * min max. "
        "The action ['choisir', expression] minimizes the expression over legal commands. "
        "Variables distance, vitesse, incertitude, temps, stagnation; in choisir, cout, risque, information. "
        "Actions attendre, sonder, sauter, interagir, tirer. Use waiting only when needed. "
        f"Brief {brief[:550]}. Controls {controles[:500]}. State {json.dumps(contexte, ensure_ascii=True)[:1450]}."
    )
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": consigne}]}]
    prompt = coach.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False) + "{"
    entree = coach.processor(text=prompt, images=[mini], return_tensors="pt").to(coach.modele.device)
    options = {"do_sample": False, "max_new_tokens": 280, "max_time": 5.8}
    if os.environ.get("GGA_PROMPT_LOOKUP") == "1":
        options["prompt_lookup_num_tokens"] = 16
    with coach.torch.inference_mode():
        sortie = coach.modele.generate(**entree, **options)
    texte = coach.processor.decode(sortie[0, entree["input_ids"].shape[1]:], skip_special_tokens=True)
    resultat, _ = json.JSONDecoder().raw_decode("{" + texte[:2500])
    if type(resultat) is not dict or set(resultat) != {"objectif", "competence"}:
        raise ValueError("Réponse stratégique inconnue.")
    i = resultat["objectif"]
    if i is not None and type(i) is not int:
        raise ValueError("Identifiant visuel invalide.")
    return i, compiler_terrain(resultat["competence"])
