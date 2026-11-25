"""Désignation sémantique compacte. Les commandes restent décidées par l'acteur."""
from __future__ import annotations

import io
import json

from PIL import Image, ImageDraw

ROLES_SCENE = {"J": "joueur", "O": "objectif", "D": "danger", "R": "ressource", "I": "interaction"}


def lire_roles_scene(texte, identifiants):
    try:
        objets, _ = json.JSONDecoder().raw_decode(texte.strip()[:600])
    except (ValueError, RecursionError):
        return {}
    if type(objets) is not list or len(objets) > 5:
        return {}
    roles = {}
    utilises = set()
    for pair in objets:
        if (type(pair) is not list or len(pair) != 2 or type(pair[0]) is not int
                or type(pair[1]) is not str or pair[0] not in identifiants
                or pair[1] not in ROLES_SCENE or pair[0] in utilises or pair[1] in roles):
            return {}
        roles[pair[1]] = pair[0]
        utilises.add(pair[0])
    return roles


def decrire_scene(coach, jpeg, brief, controles, pistes, contexte, *, annoter=False):
    with Image.open(io.BytesIO(jpeg)) as image:
        mini = image.convert("RGB")
    mini.thumbnail((448, 300))
    if annoter:
        desen = ImageDraw.Draw(mini)
        for i, x, y, _, _ in pistes:
            px, py = round(x * mini.width), round(y * mini.height)
            desen.ellipse((px-3, py-3, px+3, py+3), outline="white", width=1)
            desen.text((px+4, py-7), str(i), fill="white", stroke_width=1, stroke_fill="black")
    consigne = (
        'Return compact JSON array [[id,"O"],[id,"D"]], no prose. Identify the most relevant tracks. '
        'J controlled avatar, O immediate objective or combat opponent, D hazard or projectile, '
        'R helpful resource, I interactable. Use only listed ids; omit uncertain roles. '
        'Tracks are [id,x,y,dx,dy] in fractional screen coordinates. '
        f'Goal: {brief[:530]}. Controls: {controles[:380]}. Tracks: {pistes}. Context: {contexte[:330]}.'
    )
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": consigne}]}]
    prompt = coach.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False) + "["
    entree = coach.processor(text=prompt, images=[mini], return_tensors="pt").to(coach.modele.device)
    with coach.torch.inference_mode():
        sortie = coach.modele.generate(**entree, do_sample=False, max_new_tokens=65, max_time=2.4)
    reponse = coach.processor.decode(sortie[0, entree["input_ids"].shape[1]:], skip_special_tokens=True)
    return lire_roles_scene("[" + reponse, {p[0] for p in pistes})
