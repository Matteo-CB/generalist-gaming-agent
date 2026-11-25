"""Interpréteur borné et synthèse déclarative de contrôleurs visuels."""

from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image


PRIMITIVES_ACGX = frozenset({"repos", "poursuivre", "predire", "sonder"})
CONDITIONS_ACGX = frozenset({"proche", "incertain", "vitesse"})


def compiler_acgx(source):
    if isinstance(source, str):
        if len(source) > 1024:
            raise ValueError("Contrôleur trop volumineux.")
        try:
            source = json.loads(source)
        except RecursionError as erreur:
            raise ValueError("Contrôleur trop profond.") from erreur
    reste = 19

    def compiler_noeud(noeud, profondeur):
        nonlocal reste
        reste -= 1
        if profondeur > 4 or reste < 0:
            raise ValueError("Contrôleur hors budget.")
        if type(noeud) is str and noeud in PRIMITIVES_ACGX:
            return noeud
        if (type(noeud) is list and len(noeud) == 4 and noeud[0] == "si"
                and type(noeud[1]) is str and noeud[1] in CONDITIONS_ACGX):
            return "si", noeud[1], compiler_noeud(noeud[2], profondeur + 1), compiler_noeud(noeud[3], profondeur + 1)
        raise ValueError("Instruction de contrôleur inconnue.")

    return compiler_noeud(source, 0)


def executer_acgx(arbre, conditions):
    while isinstance(arbre, tuple):
        _, condition, vrai, faux = arbre
        arbre = vrai if conditions[condition] else faux
    return arbre


@dataclass(frozen=True)
class PropositionCausale:
    arbre: tuple | str
    piste: int
    inertiel: bool
    retard: int


def synthetiser_acgx(piste, modele, *, predictif=True):
    loi = "predire" if predictif and (modele.inertiel or modele.retard) else "poursuivre"
    stable = ["si", "vitesse", loi, "repos"] if loi == "predire" else "repos"
    programme = ["si", "incertain", "sonder", ["si", "proche", stable, loi]]
    return PropositionCausale(compiler_acgx(programme), piste, modele.inertiel, modele.retard)


def cout_commande(modele, erreur, vitesse, commande, precedentes, horizon):
    """Prédit les conséquences d'une impulsion et des commandes encore en attente."""
    position = np.zeros(2)
    attente = list(precedentes)[-modele.retard:] if modele.retard else []
    cout_min = float("inf")
    for k in range(horizon):
        entree = attente[k] if k < len(attente) else commande if k == len(attente) else (0., 0.)
        vitesse = np.clip(modele.predire(vitesse, entree), -.16, .16)
        position += vitesse
        distance = np.linalg.norm(erreur - position)
        cout_min = min(cout_min, distance)
    return float(.30 * cout_min + .70 * distance + .65 * np.linalg.norm(vitesse))


def proposer_par_gemma(coach, jpeg, brief, controles, modele, erreur):
    """Demande un arbre persistant au modèle de la compétition puis le compile."""
    with Image.open(io.BytesIO(jpeg)) as image:
        mini = image.convert("RGB")
    mini.thumbnail((336, 224))
    consigne = (
        "Propose one reusable visual controller as a JSON array only. The syntax is "
        '["si", condition, true_branch, false_branch]. Conditions are proche (close to target), '
        "incertain (model error too high), vitesse (high speed). Leaves are repos (wait), "
        "poursuivre (one-step learned control), predire (multi-step learned control), "
        "sonder (probe with a legal action). Use a conditional tree to approach and settle. "
        "Use probing when uncertain. No markdown or explanation. "
        f"Learned dynamics: {modele}. Recent prediction error: {erreur:.4f}. "
        f"Objective: {brief[:360]}. Controls: {controles[:360]}."
    )
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": consigne}]}]
    prompt = coach.processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    ) + "["
    entree = coach.processor(text=prompt, images=[mini], return_tensors="pt").to(coach.modele.device)
    options = {"max_new_tokens": 92, "do_sample": False, "max_time": 3.0}
    if os.environ.get("GGA_PROMPT_LOOKUP") == "1":
        options["prompt_lookup_num_tokens"] = 16
    with coach.torch.inference_mode():
        resultat = coach.modele.generate(**entree, **options)
    texte = coach.processor.decode(resultat[0, entree["input_ids"].shape[1]:], skip_special_tokens=True)
    arbre, _ = json.JSONDecoder().raw_decode("[" + texte[:1024])
    return compiler_acgx(arbre)
