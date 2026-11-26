"""Bounded visual programs proposed over measured RGB clusters."""
from __future__ import annotations

import io
import json
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from itertools import islice
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from agent.phase14b import compiler14b
from agent.protocole import Action


DIRECTIONS15 = ((0, -1), (0, 1), (-1, 0), (1, 0))
NOMS_DIRECTIONS15 = ("up", "down", "left", "right")


@dataclass(frozen=True)
class Cluster15:
    identifiant: str
    rgb_median: tuple[int, int, int]
    rgb_tol: int
    area_pct: float
    count: int
    moving: bool
    sample_xy: tuple[int, int]
    in_hud: bool = False
    causal_motion: float = 0.
    walkable_hint: bool = False


@dataclass(frozen=True)
class Geometrie15:
    playfield_box: tuple[int, int, int, int]
    step_px: tuple[float, float]
    discret: bool | None


def pixels15(image, taille=112, filtre=Image.Resampling.NEAREST):
    if isinstance(image, bytes):
        with Image.open(io.BytesIO(image)) as ouverte:
            ouverte.draft("RGB", (taille, taille))
            return pixels15(ouverte, taille, filtre)
    w, h = image.size
    facteur = taille / max(w, h)
    return np.asarray(image.convert("RGB").resize(
        (max(1, round(w * facteur)), max(1, round(h * facteur))), filtre))


def quantifier15(rgb):
    q = rgb.astype(np.int16) // 32
    return (q[:, :, 0] * 64 + q[:, :, 1] * 8 + q[:, :, 2]).astype(np.int16)


def composantes15(codes, regions=None):
    """Connected components of equal colors, using vectorized union and compression."""
    h, w = codes.shape
    indices = np.arange(h * w, dtype=np.int32).reshape(h, w)
    horizontal = codes[:, 1:] == codes[:, :-1]
    vertical = codes[1:, :] == codes[:-1, :]
    if regions is not None:
        horizontal &= regions[:, 1:]
        vertical &= regions[1:, :]
    a = np.concatenate((indices[:, 1:][horizontal], indices[1:, :][vertical]))
    b = np.concatenate((indices[:, :-1][horizontal], indices[:-1, :][vertical]))
    parents = indices.ravel().copy()
    while len(a):
        ra, rb = parents[a], parents[b]
        haut, bas = np.maximum(ra, rb), np.minimum(ra, rb)
        modifie = haut != bas
        if not np.any(modifie):
            break
        np.minimum.at(parents, haut[modifie], bas[modifie])
        nouveau = parents[parents]
        while not np.array_equal(nouveau, parents):
            parents, nouveau = nouveau, nouveau[nouveau]
        a, b = a[modifie], b[modifie]
    return parents.reshape(h, w)


def clusters15(frames):
    """Use three RGB thumbnails with identical dimensions."""
    if len(frames) != 3 or any(f.shape != frames[0].shape for f in frames):
        raise ValueError("Trois images RGB de même taille sont requises")
    pile = np.stack(frames)
    n, h, w, _ = pile.shape
    couleurs = np.stack([quantifier15(frame) for frame in pile])
    hist = np.bincount(couleurs.ravel(), minlength=512)
    cumul = np.concatenate(([0], hist.cumsum()))
    ordre = np.argsort(couleurs.ravel(), kind="stable")
    palette = pile.reshape(-1, 3)[ordre]
    bord = np.concatenate((couleurs[:, 0, :].ravel(), couleurs[:, -1, :].ravel(),
                          couleurs[:, :, 0].ravel(), couleurs[:, :, -1].ravel()))
    fond = np.bincount(bord, minlength=512).argmax()
    hist[fond] = 0
    change = np.zeros((h, w), dtype=bool)
    for avant, apres in zip(couleurs, couleurs[1:]):
        change |= avant != apres
    energie = np.bincount(couleurs[:, change].ravel(), minlength=512)
    note = np.sqrt(hist) * (1 + .6 * energie / np.maximum(hist, 1))
    note *= np.minimum(1., pile.size / 3 * .22 / np.maximum(hist, 1))
    ids = palette_distincte15(note, hist, couleurs[-1], h, w)
    if not ids:
        return ()
    mesures = []
    courant = couleurs[-1]
    etiquette = composantes15(courant, np.isin(courant, ids))
    for code in ids:
        rgb = palette[cumul[code]:cumul[code + 1]]
        mediane = np.median(rgb, axis=0).astype(np.int16)
        ecarts = np.abs(rgb.astype(np.int16) - mediane).max(axis=1)
        tol = int(np.clip(np.partition(ecarts, int(.90 * (len(ecarts) - 1)))[int(.90 * (len(ecarts) - 1))] + 5, 8, 35))
        masques = couleurs == code
        centres = [np.mean(np.argwhere(m), axis=0) for m in masques if m.any()]
        avance = any(np.linalg.norm(centres[i] - centres[i - 1]) > 1.6 for i in range(1, len(centres)))
        y, x = np.nonzero(masques[-1])
        taille = np.bincount(etiquette[y, x], minlength=h * w)
        if len(x):
            bon = etiquette[y, x] == taille.argmax()
            x, y = x[bon], y[bon]
        point = (round(float(x.mean()) * 999 / max(1, w - 1)),
                 round(float(y.mean()) * 999 / max(1, h - 1))) if len(x) else (0, 0)
        mesures.append(Cluster15(f"C{len(mesures)}", tuple(map(int, mediane)), tol,
                                  round(100 * int(hist[code]) / (n * h * w), 2),
                                  int(np.count_nonzero(taille >= 2)), avance, point))
    return tuple(mesures)


def palette_distincte15(note, hist, courant, h, w):
    frequences = np.bincount(courant.ravel(), minlength=512)
    candidats = np.flatnonzero((hist >= max(4, h * w * .0005)) & (frequences >= 2))
    couleur = np.column_stack((candidats // 64, candidats // 8 % 8, candidats % 8)).astype(float)
    richesse = note[candidats] ** .28
    distance = np.full(len(candidats), 3.)
    choisis = []
    for _ in range(min(12, len(candidats))):
        score = richesse * np.minimum(4., distance)
        k = int(score.argmax())
        choisis.append(candidats[k])
        richesse[k] = 0.
        d = np.linalg.norm(couleur - couleur[k], axis=1)
        distance = np.minimum(distance, np.maximum(.35, d))
    return choisis


def annoter15(image, clusters):
    im = image.convert("RGB").copy()
    im.thumbnail((576, 576), Image.Resampling.LANCZOS)
    dessin = ImageDraw.Draw(im)
    for c in clusters:
        if not c.count and c.sample_xy == (0, 0):
            continue
        x, y = (p * (n - 1) // 999 for p, n in zip(c.sample_xy, im.size))
        dessin.ellipse((x - 3, y - 3, x + 3, y + 3), outline="white")
        u, v = min(x + 5, im.width - 24), max(0, y - 11)
        dessin.rectangle((u, v, u + 21, v + 11), fill="black")
        dessin.text((u + 1, v - 1), c.identifiant, fill="white")
    return im


def delta15(a, b):
    return float(np.mean(np.max(np.abs(a.astype(np.int16) - b), axis=2) > 18))


def periode15(projection):
    p = projection.astype(float)
    p -= p.mean()
    if len(p) < 14 or np.linalg.norm(p) < 1e-6:
        return None
    taille = range(3, min(24, len(p) // 3) + 1)
    accords = {}
    for k in taille:
        haut, bas = p[k:], p[:-k]
        accords[k] = float(haut @ bas / max(.001, np.linalg.norm(haut) * np.linalg.norm(bas)))
    pics = {k: v for k, v in accords.items()
            if v > accords.get(k-1, 1.) and v >= accords.get(k+1, 1.)}
    max_corr = max(pics.values(), default=0.)
    if max_corr < .15:
        return None
    return min(k for k, v in pics.items() if v >= max(.15, .78 * max_corr))


def geometrie15(frames, transitions=(), taille_sortie=None):
    """Infer the playfield from motion and tile spacing from repeated scene edges."""
    h, w = frames[0].shape[:2]
    repos = [m for mouvement, m in transitions if not mouvement]
    commandes = [m for mouvement, m in transitions if mouvement]
    discret = None if len(repos) < 3 or not commandes else (
        float(np.median(repos[-5:])) < .001 and max(commandes) >= .001)
    pile = np.asarray(frames, dtype=np.int16)
    masque = np.max(np.ptp(pile, axis=0), axis=2) > 24
    x0, x1, y0, y1 = 0, w, 0, h
    bord = np.concatenate((pile[:, 0, :], pile[:, -1, :]), axis=1)
    fond = np.median(bord.reshape(-1, 3), axis=0)
    actif = np.max(np.abs(pile - fond), axis=3).mean(axis=0) > 20
    rx = np.flatnonzero(actif.mean(axis=0) > .27)
    ry = np.flatnonzero(actif.mean(axis=1) > .27)
    if len(rx) >= w * .45 and len(ry) >= h * .45:
        x0, x1, y0, y1 = int(rx[0]), int(rx[-1]+1), int(ry[0]), int(ry[-1]+1)
    xs = np.flatnonzero(masque.mean(axis=0) > .045)
    ys = np.flatnonzero(masque.mean(axis=1) > .045)
    if (x0, x1, y0, y1) == (0, w, 0, h) and len(xs) >= w * .35 and len(ys) >= h * .35:
        x0, x1 = max(0, xs[0] - 2), min(w, xs[-1] + 3)
        y0, y1 = max(0, ys[0] - 2), min(h, ys[-1] + 3)
    vue = pile[:, y0:y1, x0:x1, :]
    px = periode15(np.abs(np.diff(vue, axis=2)).mean(axis=(0, 1, 3)))
    py = periode15(np.abs(np.diff(vue, axis=1)).mean(axis=(0, 2, 3)))
    if px is None and py is None:
        return None
    px, py = px or py, py or px
    cible_h, cible_w = taille_sortie or (h, w)
    sx, sy = cible_w/w, cible_h/h
    return Geometrie15((round(x0*sx),round(y0*sy),round(x1*sx),round(y1*sy)),
                       (float(px*sx),float(py*sy)), discret)


@dataclass(frozen=True)
class Programme15:
    mode: str
    avatar_id: str
    target_ids: tuple[str, ...]
    hazard_ids: tuple[str, ...]
    wall_ids: tuple[str, ...]
    move_keys: tuple[str | None, ...]
    action_key: str | None = None
    aim_pointer: str = "none"


def schema15(clusters, touches, ops):
    groupe = {"type": "string", "enum": [c.identifiant for c in clusters]}
    cle = {"anyOf": [{"type": "null"}, {"type": "string", "enum": sorted(set(touches))}]} if touches else {"type": "null"}
    groupes = {"type": "array", "items": groupe, "maxItems": 3}
    commun = {"avatar_id": groupe, "hazard_ids": groupes, "move_keys": {
        "type": "object", "properties": dict.fromkeys(NOMS_DIRECTIONS15, cle),
        "required": list(NOMS_DIRECTIONS15), "additionalProperties": False}}
    variantes = {
        "grid_bfs": {"goal_ids": groupes, "wall_ids": groupes, "action_key": cle},
        "reflex_action": {"target_ids": groupes, "aim_pointer": {
            "type": "string", "enum": [op for op in ("none", "h", "c") if op == "none" or op in ops]}}}
    alternatives = []
    for mode, autres in variantes.items():
        proprietes = {"mode": {"const": mode}, **commun, **autres}
        alternatives.append({"type": "object", "properties": proprietes,
                             "required": list(proprietes), "additionalProperties": False})
    return {"oneOf": alternatives}


def lire15(texte, clusters, touches, ops):
    """Validate independently of the model's constrained decoder."""
    if len(texte) > 2500:
        raise ValueError("Réponse hors budget")
    objet = json.loads(texte)
    if not isinstance(objet, dict):
        raise ValueError("Objet JSON attendu")
    schema = schema15(clusters, touches, ops)
    mode = objet.get("mode")
    modele = next((s for s in schema["oneOf"] if s["properties"]["mode"]["const"] == mode), None)
    if modele is None or set(objet) != set(modele["required"]):
        raise ValueError("Champs de programme invalides")
    noms = {c.identifiant for c in clusters}
    avatar = objet["avatar_id"]
    if not isinstance(avatar, str) or avatar not in noms:
        raise ValueError("Avatar hors clusters observés")
    ancre = next(c for c in clusters if c.identifiant == avatar)
    if ancre.in_hud:
        raise ValueError(f"{avatar} est uniquement dans le HUD")
    if ancre.causal_motion < .12 and any(c.causal_motion >= .24 and not c.in_hud for c in clusters):
        raise ValueError(f"{avatar} ne répond pas aux commandes alors que d'autres clusters y répondent")
    def ids(nom):
        v = objet.get(nom, [])
        if not isinstance(v, list) or len(v) > 3 or any(not isinstance(k, str) or k not in noms for k in v):
            raise ValueError(f"Clusters hors catalogue: {nom}")
        if avatar in v or len(set(v)) != len(v):
            raise ValueError(f"Rôles ambigus: {nom}")
        return tuple(v)
    cles = objet["move_keys"]
    if not isinstance(cles, dict) or set(cles) != set(NOMS_DIRECTIONS15):
        raise ValueError("Directions incomplètes")
    mouvement = tuple(cles[x] for x in NOMS_DIRECTIONS15)
    listes = [k for k in mouvement if k is not None]
    if any(not isinstance(k, str) or k not in touches for k in listes) or len(set(listes)) != len(listes):
        raise ValueError("Direction illégale ou répétée")
    pointeur = objet.get("aim_pointer", "none")
    action = objet.get("action_key")
    if (pointeur not in ("none", "h", "c") or pointeur != "none" and pointeur not in ops
            or action is not None and (not isinstance(action, str) or action not in touches)):
        raise ValueError("Commande facultative hors capacités")
    if (mode == "grid_bfs" and len(listes) != 4) or (not listes and pointeur == "none"):
        raise ValueError("Aucune commande exploitable pour cette primitive")
    return Programme15(mode, avatar, ids("goal_ids" if mode == "grid_bfs" else "target_ids"),
                       ids("hazard_ids"), ids("wall_ids"), mouvement, action, pointeur)


def masque15(image, cluster):
    lo = np.maximum(0, np.array(cluster.rgb_median, dtype=np.int16) - cluster.rgb_tol)
    hi = np.minimum(255, np.array(cluster.rgb_median, dtype=np.int16) + cluster.rgb_tol)
    return ((image[:, :, 0] >= lo[0]) & (image[:, :, 0] <= hi[0]) &
            (image[:, :, 1] >= lo[1]) & (image[:, :, 1] <= hi[1]) &
            (image[:, :, 2] >= lo[2]) & (image[:, :, 2] <= hi[2]))


def points15(masque):
    y, x = np.nonzero(masque)
    if not len(x) or len(x) > masque.size * .25:
        return np.empty((0, 2), dtype=float)
    etiquettes = composantes15(masque, masque)[y, x]
    _, groupes = np.unique(etiquettes, return_inverse=True)
    compte = np.bincount(groupes)
    order = np.argsort(-compte, kind="stable")[:16]
    return np.column_stack((np.bincount(groupes, weights=x)[order] / compte[order],
                            np.bincount(groupes, weights=y)[order] / compte[order]))


def direction_commande15(cles):
    if len(cles) != 1:
        return None
    key = str(next(iter(cles))).casefold()
    return {"arrowup":0,"up":0,"w":0,"z":0,"arrowdown":1,"down":1,"s":1,
            "arrowleft":2,"left":2,"a":2,"q":2,"arrowright":3,"right":3,"d":3}.get(key)


def causaliser15(clusters, images, paires):
    """Rate directional motion and sample the background revealed by a moving body."""
    references = tuple(dict.fromkeys(i for a,_,b in paires for i in (a,b))) or tuple(range(len(images)))
    h,w = images[0].shape[:2]
    caches = {c.identifiant: {i:points15(masque15(images[i],c)) for i in references} for c in clusters}
    notes, sillages = {}, {}
    for c in clusters:
        poses = caches[c.identifiant]
        visibles = np.concatenate(list(poses.values()))
        hud = bool(len(visibles) and not np.any((visibles[:,1] >= h*.08) & (visibles[:,1] <= h*.92)))
        hud |= not len(visibles) and (c.sample_xy[1] < 80 or c.sample_xy[1] > 920)
        votes, total, traces = 0., 0, []
        for a,d,b in paires:
            if d is None:
                continue
            avant, apres = poses[a], poses[b]
            if not len(avant) or not len(apres):
                continue
            avant = avant[(avant[:,1] >= h*.08) & (avant[:,1] <= h*.92)]
            apres = apres[(apres[:,1] >= h*.08) & (apres[:,1] <= h*.92)]
            if not len(avant) or not len(apres):
                continue
            differences = apres[None,:,:]-avant[:,None,:]
            distances = np.linalg.norm(differences,axis=2)
            ia,ib = np.unravel_index(distances.argmin(),distances.shape)
            distance = distances[ia,ib]
            total += 1
            if 1.2 <= distance <= max(w,h)*.17:
                direction = d if isinstance(d, tuple) else DIRECTIONS15[d]
                accord = float(differences[ia,ib] @ direction / distance)
                votes += max(0.,accord) if accord >= .60 else -.35
                if accord >= .60:
                    traces.append((b,avant[ia],apres[ib]))
        score = round(max(0.,votes)/(total+3),3) if total >= 3 and not hud else 0.
        notes[c.identifiant] = (hud,score)
        sillages[c.identifiant] = traces
    mobiles = sorted(clusters,key=lambda c:-notes[c.identifiant][1])[:2]
    sols = [t for c in mobiles if notes[c.identifiant][1]>=.18 for t in sillages[c.identifiant]]
    res = []
    for c in clusters:
        hud,score = notes[c.identifiant]
        support = 0
        for i,avant,apres in sols:
            for pos in (avant,apres):
                x,y = map(round,pos)
                voisinage = images[i][max(0,y-2):y+3,max(0,x-2):x+3]
                support += bool(voisinage.size and masque15(voisinage,c).mean()>=.25)
        res.append(replace(c,in_hud=hud,causal_motion=score,
                           walkable_hint=bool(sols and support >= max(2,len(sols)) and score < .12)))
    return tuple(res)


def chemin15(murs, depart, buts, visites, *, loin=False):
    """Reach a visible goal first, then the nearest unvisited reachable tile."""
    h, w = murs.shape
    parents = {depart: None}
    file = deque([depart])
    frontier = None
    trouve = None
    while file:
        case = file.popleft()
        if case in buts and case != depart:
            trouve = case
            break
        if (frontier is None or loin) and case not in visites and case != depart:
            frontier = case
            if not buts and not loin:
                break
        for i, (dx, dy) in enumerate(DIRECTIONS15):
            x, y = case[0] + dx, case[1] + dy
            if 0 <= x < w and 0 <= y < h and not murs[y, x] and (x, y) not in parents:
                parents[x, y] = (case, i)
                file.append((x, y))
    cible = trouve if trouve is not None else frontier
    if cible is None:
        return [], False
    parcours = []
    while parents[cible] is not None:
        cible, i = parents[cible]
        parcours.append(i)
    return list(reversed(parcours)), trouve is not None


@dataclass
class EtatPilotage15:
    avatar: np.ndarray | None = None
    danger: np.ndarray | None = None
    visites: set = field(default_factory=set)
    causal: bool = False
    murs_observes: set = field(default_factory=set)
    attente: tuple | None = None
    depart: tuple | None = None
    avance_confirmee: bool = False


def intention15(p, clusters, image, geometrie, etat):
    table = {c.identifiant: c for c in clusters}
    if etat.causal:
        p = replace(p, wall_ids=tuple(k for k in p.wall_ids if not table[k].walkable_hint))
    noms = set((p.avatar_id, *p.target_ids, *p.hazard_ids, *p.wall_ids))
    masques = {k: masque15(image, table[k]) for k in noms}
    surface = float(masques[p.avatar_id].mean())
    preuve = {"ancre": False, "trajet_bfs": False, "vers_but": False, "area_avatar_pct": round(surface * 100, 2)}
    candidats = points15(masques[p.avatar_id])
    if not len(candidats):
        return (), preuve
    avatar = candidats[0] if etat.avatar is None else candidats[np.argmin(np.linalg.norm(candidats-etat.avatar, axis=1))]
    etat.avatar = avatar
    preuve["ancre"] = True
    if p.mode == "grid_bfs":
        if geometrie is None or geometrie.discret is False and not etat.causal:
            return (), preuve
        return _grille15(p, masques, geometrie, avatar, etat, preuve)
    return _reflexe15(p, masques, avatar, etat, preuve, image.shape[:2])


def _grille15(p, masques, g, avatar, etat, preuve):
    x0, y0, x1, y1 = g.playfield_box
    dx, dy = g.step_px
    # Anchor grid phase on the observed body, so scrolling does not move the lattice.
    xs = np.arange(avatar[0] - np.floor((avatar[0] - x0) / dx) * dx, x1, dx).astype(int)
    ys = np.arange(avatar[1] - np.floor((avatar[1] - y0) / dy) * dy, y1, dy).astype(int)
    if not (2 <= len(xs) <= 40 and 2 <= len(ys) <= 40 and x0 <= avatar[0] < x1 and y0 <= avatar[1] < y1):
        return (), preuve
    echantillon = np.ix_(ys, xs)
    murs = np.zeros((len(ys), len(xs)), dtype=bool)
    if p.wall_ids:
        occupation = np.logical_or.reduce([masques[k] for k in p.wall_ids])
        marge_x, marge_y = max(1, round(dx*.42)), max(1, round(dy*.42))
        ga, dr = np.maximum(x0, xs-marge_x), np.minimum(x1, xs+marge_x+1)
        haut, bas = np.maximum(y0, ys-marge_y), np.minimum(y1, ys+marge_y+1)
        cumul = np.pad(occupation.cumsum(0).cumsum(1), ((1,0),(1,0)))
        nombre = cumul[np.ix_(bas,dr)]-cumul[np.ix_(haut,dr)]-cumul[np.ix_(bas,ga)]+cumul[np.ix_(haut,ga)]
        murs |= nombre >= (.45 if etat.causal else .23)*np.outer(bas-haut,dr-ga)
    for k in p.hazard_ids:
        murs |= masques[k][echantillon]
    depart = (int(np.argmin(np.abs(xs - avatar[0]))), int(np.argmin(np.abs(ys - avatar[1]))))
    etat.depart = depart
    if etat.causal:
        if etat.avance_confirmee and etat.attente:
            origine, cible = etat.attente
            if depart == origine:
                etat.murs_observes.add(cible)
            etat.attente = None
            etat.avance_confirmee = False
        for i,j in etat.murs_observes:
            if 0 <= j < len(ys) and 0 <= i < len(xs):
                murs[j,i] = True
        murs[depart[1], depart[0]] = False
    if murs[depart[1], depart[0]]:
        preuve["avatar_bloque"] = True
        i, j = depart
        xx, yy = xs[i], ys[j]
        mx, my = max(1, round(dx*.42)), max(1, round(dy*.42))
        zone = np.s_[max(y0, yy-my):min(y1, yy+my+1), max(x0, xx-mx):min(x1, xx+mx+1)]
        preuve["obstacles_depart"] = {
            k: round(float(masques[k][zone].mean()), 2) for k in (*p.wall_ids, *p.hazard_ids)}
        return (), preuve
    buts = set()
    for identifiant in p.target_ids:
        for x, y in points15(masques[identifiant]):
            if x0 <= x < x1 and y0 <= y < y1:
                buts.add((int(np.argmin(np.abs(xs - x))), int(np.argmin(np.abs(ys - y)))))
    etat.visites.add(depart)
    if depart in buts and p.action_key:
        return (p.action_key,), preuve
    chemin, but = chemin15(murs, depart, buts, etat.visites, loin=etat.causal)
    preuve.update(trajet_bfs=bool(chemin), vers_but=but)
    return tuple(p.move_keys[i] for i in chemin[:4]), preuve


def _reflexe15(p, masques, avatar, etat, preuve, taille):
    def proches(ids):
        pts = [points15(masques[k]) for k in ids]
        points = np.concatenate(pts) if pts else np.empty((0, 2))
        return points[np.argmin(np.linalg.norm(points-avatar, axis=1))] if len(points) else None
    cible, danger = proches(p.target_ids), proches(p.hazard_ids)
    direction = np.zeros(2)
    risque = 0.
    if cible is not None:
        vecteur = cible - avatar
        direction += vecteur / max(1., np.linalg.norm(vecteur))
    if danger is not None:
        vitesse = danger - etat.danger if etat.danger is not None else np.zeros(2)
        valeur = danger - avatar
        if np.linalg.norm(vitesse) > 14:
            vitesse[:] = 0.
        ttc = float(np.clip(-(valeur @ vitesse) / max(1., vitesse @ vitesse), 0, 3))
        fuite = -(valeur + ttc * vitesse)
        secteur = np.linalg.norm(fuite)
        risque = max(0., 1 - secteur / (min(taille) * .27))
        direction += 2.6 * risque * fuite / max(1., secteur)
    etat.danger = danger
    cle = [k for k, (dx, dy) in zip(p.move_keys, DIRECTIONS15)
           if k is not None and dx * direction[0] + dy * direction[1] >= .36]
    if cible is not None and p.aim_pointer != "none":
        h, w = taille
        x, y = round(cible[0] * 999 / max(1, w-1)), round(cible[1] * 999 / max(1, h-1))
        cle.append(f"{p.aim_pointer}{x},{y}")
    preuve["risque"] = round(risque, 3)
    return ("+".join(cle),) if cle else (), preuve


def compiler15(programme, plan, cap, ops, w, h):
    if not plan:
        return None
    if programme.mode == "grid_bfs":
        pas = []
        for cle in plan:
            pas += [{"keys": [cle], "duration_ms": 90}, {"keys": [], "duration_ms": 50}]
        return cap.verifier(Action("sequence", {"steps": pas}, {"phase": "autopilot15bfs"}), w, h)
    action = compiler14b(list(plan), cap, ops, w, h)
    if action is None or action.tool != "sequence":
        return None
    pas = [dict(p) for p in action.params["steps"]]
    # Continuous reflexes expire after one decision interval. A distinct click keeps its release.
    if len(pas) == 1:
        pas[0]["duration_ms"] = 200
    return cap.verifier(Action("sequence", {"steps": pas}, {"phase": "autopilot15reflexe"}), w, h)


def assainir15(programme, clusters, reserve, geometrie):
    if programme.mode != "grid_bfs" or geometrie is None:
        return programme
    table = {c.identifiant:c for c in clusters}
    dx,dy = (max(1,round(p*.42)) for p in geometrie.step_px)
    tests = []
    for image in reserve:
        pts = points15(masque15(image,table[programme.avatar_id]))
        if len(pts):
            x,y = map(round,pts[0])
            tests.append(image[max(0,y-dy):y+dy+1,max(0,x-dx):x+dx+1])
    murs = tuple(k for k in programme.wall_ids if not table[k].walkable_hint
                 and (not tests or 2*sum(masque15(p,table[k]).mean()>=.25 for p in tests)<=len(tests)))
    return replace(programme,wall_ids=murs)


def verifier_replay15(p, clusters, reserve, geometrie, compiler, controle, *, causal=False):
    if causal:
        a = next(c for c in clusters if c.identifiant == p.avatar_id)
        if a.in_hud or a.causal_motion < .12 and any(c.causal_motion>=.24 and not c.in_hud for c in clusters):
            return {"valide":False,"diagnostic":f"{a.identifiant} est un HUD ou ne répond pas aux commandes",
                    "ancrages":0,"trajets_bfs":0,"actions_distinctes":0,"temps_ms":0.,"details":[]}
    t0 = perf_counter()
    details, actions = [], set()
    etat = EtatPilotage15(causal=causal)
    for image in reserve:
        debut = perf_counter()
        plan, observation = intention15(p, clusters, image, geometrie, etat)
        action = compiler(p, plan)
        ok = False
        if action is not None:
            try:
                controle(action)
                actions.add(plan)
                ok = True
            except (TypeError, ValueError):
                pass
        observation.update(plan=plan, legal=ok, ms=1000 * (perf_counter() - debut))
        details.append(observation)
    total = 1000 * (perf_counter() - t0)
    ancres = sum(r["ancre"] for r in details)
    voies = sum(r["trajet_bfs"] and r["legal"] for r in details)
    validite = all(d["legal"] for d in details if d["plan"])
    raison = []
    if ancres < max(5, .6 * len(details)):
        raison.append(f"{p.avatar_id} absent sur {len(details)-ancres}/{len(details)} captures")
    if any(d["area_avatar_pct"] > 25 for d in details):
        raison.append(f"{p.avatar_id} couvre jusqu'à {max(d['area_avatar_pct'] for d in details):.1f}% de l'écran")
    if p.mode == "grid_bfs" and voies < (4 if causal else 3):
        bloques = sum(d.get("avatar_bloque", False) for d in details)
        raison.append(f"BFS: {voies} trajets valides sur {len(details)} captures")
        if bloques:
            mesures = [d["obstacles_depart"] for d in details if d.get("avatar_bloque")]
            obstacles = ", ".join(f"{k}={100*np.mean([m[k] for m in mesures]):.0f}%"
                                  for k in p.wall_ids + p.hazard_ids)
            raison.append(f"Départ {p.avatar_id} bloqué par {obstacles} sur {bloques}/{len(details)} captures. "
                          "Revérifier quel sprite est le corps contrôlé et corriger avatar_id ou les obstacles. "
                          "Changer les objectifs seuls ne corrige pas le départ.")
    if p.mode != "grid_bfs" and len(actions) < 2:
        raison.append(f"{len(actions)} actions distinctes")
    if not validite:
        raison.append("Une intention a échoué au contrôle SDK")
    limite = 4 if causal else 8
    if total >= 40 or any(d["ms"] >= limite for d in details):
        raison.append(f"Temps de validation {total:.1f} ms, pic {max(d['ms'] for d in details):.1f} ms")
    return {"valide": len(details) == 7 and not raison, "diagnostic": "; ".join(raison),
            "ancrages": ancres, "trajets_bfs": voies, "actions_distinctes": len(actions),
            "temps_ms": total, "details": details}


def reparer15(proposer, verifier, clusters, touches, ops):
    historique = []
    diagnostic = ""
    for _ in range(3):
        texte = ""
        try:
            texte = proposer(diagnostic, historique[-1]["reponse"] if historique else "")
            p = lire15(texte, clusters, touches, ops)
            resultat = verifier(p)
            diagnostic = resultat["diagnostic"]
        except (OSError, TypeError, ValueError) as exc:
            p, diagnostic = None, str(exc)
            resultat = {"valide": False, "diagnostic": diagnostic}
        historique.append({"reponse": texte, **resultat})
        if resultat["valide"]:
            return p, historique
    return None, historique


@dataclass
class Controle15:
    programme: Programme15
    clusters: tuple[Cluster15, ...]
    geometrie: Geometrie15 | None
    debut: float
    dernier_changement: float
    absences: int = 0
    etat: EtatPilotage15 = field(default_factory=EtatPilotage15)
    repere: np.ndarray | None = None
    progression_t: float | None = None

    def tick(self, pixels, t, delta, etat_semantique):
        if delta >= .004:
            self.dernier_changement = t
        reveil = ("menu_ou_fin" if etat_semantique in {"MENU", "GAME_OVER", "SHOP"} else
                  "transition" if delta > .25 else "timeout" if t - self.debut >= 45 else
                  "ecran_fige" if t - self.dernier_changement >= 3 else None)
        if reveil:
            return (), reveil, {}
        plan, preuve = intention15(self.programme, self.clusters, pixels, self.geometrie, self.etat)
        if self.etat.causal:
            if self.progression_t is None:
                self.progression_t = t
            avatar = self.etat.avatar
            taille_case = max(self.geometrie.step_px) if self.geometrie else min(pixels.shape[:2])*.05
            if preuve["ancre"] and avatar is not None and (self.repere is None or
                    np.linalg.norm(avatar-self.repere) > 2*taille_case):
                self.repere = avatar.copy()
                self.progression_t = t
            if t-self.progression_t >= 12.:
                return (), "stagne", preuve
        self.absences = 0 if preuve["ancre"] else self.absences + 1
        return plan, "ancre_absente" if self.absences >= 3 else None, preuve


def table_clusters15(clusters):
    return [asdict(c) for c in islice(clusters, 12)]
