"""Phase 26B: tile worlds, exact solvers, verified steps, sandboxed tools and the five-tier arbitration.

The five micro-environments are synthetic games drawn at 20 FPS by this file; none borrows a colour, a size
or a rule from the bench or from the public games.
"""
import math
import time

import numpy as np
import pytest

from agent.grille26 import (LOOK26B, OUVERT26B, SENS26B, VERROU26B, Croyance26b, Foulee26b, Monde26b, Salles26b,
                            Sokoban26b, Trame26b, Tuiles26b, bfs_masque26b, deplacement26b, trame_fft26b)

TOUCHES = ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown")
FOND, SOL, MUR, TRAIT = (18, 20, 30), (40, 52, 66), (96, 104, 120), (26, 30, 40)
JOUEUR, CAISSE, CIBLE, GEMME, CLE, PORTE, MONSTRE, SORTIE = (
    (244, 244, 236), (190, 110, 50), (250, 226, 90), (60, 222, 204), (252, 180, 40), (150, 80, 236),
    (228, 64, 72), (84, 206, 120))


def gris(rgb):
    return ((rgb.astype(np.uint16) @ np.array([77, 150, 29], np.uint16)) >> 8).astype(np.uint8)


class MondeTuiles:
    """A turn-based tile game: walls, boxes and goals, things to take, a locked door, rooms, a patroller."""

    def __init__(self, salles, tuile=20, marge=(14, 34), quadrillage=True, sens=None):
        self.salles = [[list(l) for l in s] for s in salles]
        self.T, self.mx, self.my, self.quadrillage = tuile, marge[0], marge[1], quadrillage
        self.sens = sens or SENS26B
        self.salle = 0
        self.R, self.C = len(self.salles[0]), len(self.salles[0][0])
        self.cles = self.points = self.pas = self.coups = 0
        self.gagne = False
        self.fondu = []
        self.sous = {}
        for s, grille in enumerate(self.salles):
            for r, ligne in enumerate(grille):
                for c, x in enumerate(ligne):
                    if x == "@":
                        self.salle, self.joueur = s, (r, c)
                        ligne[c] = "."
                    elif x == "+":                              # a box that starts on a goal
                        self.sous[(s, r, c)] = "*"
                        ligne[c] = "$"
        self.depart = (self.salle, self.joueur)
        self.vies = 3
        self.boite = (0, 0, self.mx*2+self.C*self.T, self.my+self.R*self.T+10)

    # -- drawing
    def image(self, alpha=1.):
        T = self.T
        img = np.empty((self.boite[3], self.boite[2], 3), np.uint8)
        img[:] = FOND
        img[6:16, 10:90] = (210, 210, 210)                      # a strip of HUD
        grille = self.salles[self.salle]
        for r in range(self.R):
            for c in range(self.C):
                y, x = self.my+r*T, self.mx+c*T
                x1, y1 = (x+T-1, y+T-1) if self.quadrillage else (x+T, y+T)
                tuile = img[y:y1, x:x1]
                if self.quadrillage:
                    img[y:y+T, x:x+T] = TRAIT
                    tuile = img[y:y1, x:x1]
                v = grille[r][c]
                tuile[:] = MUR if v == "#" else PORTE if v == "D" else SORTIE if v == ">" else SOL
                marque = v == "*" or self.sous.get((self.salle, r, c)) == "*"
                if marque:
                    tuile[3:T-4, 3:T-4] = CIBLE
                    tuile[5:T-6, 5:T-6] = SOL
                if v == "$":
                    tuile[4:T-5, 4:T-5] = CAISSE
                elif v in "gk":
                    a = 7 if v == "g" else 5
                    tuile[a:T-a-1, a:T-a-1] = GEMME if v == "g" else CLE
                elif v == "m":
                    tuile[3:T-4, 3:T-4] = MONSTRE
                if (r, c) == self.joueur:
                    tuile[4:T-5, 4:T-5] = JOUEUR
        if alpha < 1.:
            img = (img*alpha).astype(np.uint8)
        return img

    # -- rules
    def _case(self, r, c):
        return self.salles[self.salle][r][c] if 0 <= r < self.R and 0 <= c < self.C else None

    def appuyer(self, touche):
        self.coups += 1
        self.fondu = []
        dr, dc = self.sens[touche]
        r, c = self.joueur[0]+dr, self.joueur[1]+dc
        grille = self.salles[self.salle]
        v = self._case(r, c)
        if v is None:
            return self._bord(dr, dc)
        if v == "m":
            self.vies -= 1                                       # walking into a patroller is a touch
        if v in "#m" or (v == "D" and not self.cles):
            return self._monstres()
        if v == "$":
            w = self._case(r+dr, c+dc)
            if w not in (".", "*"):
                return self._monstres()
            if w == "*":
                self.sous[(self.salle, r+dr, c+dc)] = "*"
            grille[r+dr][c+dc] = "$"
            grille[r][c] = self.sous.pop((self.salle, r, c), ".")
            v = grille[r][c]
        if v == "D":
            self.cles -= 1
            grille[r][c] = "."
        elif v == "g":
            self.points += 1
            grille[r][c] = "."
        elif v == "k":
            self.cles += 1
            grille[r][c] = "."
        elif v == ">":
            self.gagne = True
        self.joueur = (r, c)
        self.pas += 1
        if any(x == "$" for l in grille for x in l) and not any(
                x == "$" and self.sous.get((self.salle, i, j)) != "*" for i, l in enumerate(grille)
                for j, x in enumerate(l)):
            self.gagne = True
        self._monstres()

    def _bord(self, dr, dc):
        suivante = self.portails.get((self.salle, self.joueur, (dr, dc))) if hasattr(self, "portails") else None
        if suivante is None:
            return
        avant = self.image()
        self.salle, self.joueur = suivante
        apres = self.image()
        self.fondu = [(avant*.5).astype(np.uint8), (apres*.5).astype(np.uint8)]    # two frames of fade
        self.pas += 1

    def _monstres(self):
        grille = self.salles[self.salle]
        for r in range(self.R):
            for c in range(self.C):
                if grille[r][c] == "m":
                    sens = self.patrouille.get((self.salle, r, c), (0, 1))
                    cible = (r+sens[0], c+sens[1])
                    if cible == self.joueur:
                        self.vies -= 1                           # and so is a patroller walking into you
                    if self._case(*cible) != "." or cible == self.joueur:
                        sens = (-sens[0], -sens[1])
                        cible = (r+sens[0], c+sens[1])
                    self.patrouille.pop((self.salle, r, c), None)
                    if self._case(*cible) == "." and cible != self.joueur:
                        grille[r][c], grille[cible[0]][cible[1]] = ".", "M"
                        self.patrouille[(self.salle, *cible)] = sens
                    else:
                        self.patrouille[(self.salle, r, c)] = sens
        for ligne in grille:
            for c, x in enumerate(ligne):
                if x == "M":
                    ligne[c] = "m"

    patrouille = {}


def piloter(env, monde, limite=400, touches=TOUCHES):
    """Play `env` with nothing but the tile world: still frames in, verified key presses out."""
    t, joues, journal = 0., 0, []

    def voir():
        nonlocal t
        t += .2
        rgb = env.image()
        return monde.regarder(rgb, gris(rgb), env.boite, t)

    for _ in range(3):
        voir()
    while joues < limite and not env.gagne:
        plan = monde.proposer(touches)
        if not plan:
            break
        for touche in plan:
            monde.attendre(touche)
            env.appuyer(touche)
            joues += 1
            for image in env.fondu:
                t += .05
                monde.regarder(image, gris(image), env.boite, t)
            for _ in range(4):
                if voir():
                    break
            resultat = monde.pas(touche, t)
            journal.append((touche, resultat.genre))
            if resultat.genre not in ("avance", "pousse") or env.gagne:
                break
    return joues, journal


# ---- the lattice ----

def test_trame_fft_lit_le_pas_et_la_phase_d_un_plateau_quadrille():
    env = MondeTuiles([["#######", "#..@..#", "#.....#", "#.....#", "#######"]], tuile=22, marge=(17, 31))
    img = env.image()
    trame = trame_fft26b(gris(img), env.boite)
    assert trame is not None and trame.source == "fft"
    assert abs(trame.tw-22) <= .6 and abs(trame.th-22) <= .6
    assert abs((trame.ox-17) % 22) <= 1.5 or abs((trame.ox-17) % 22-22) <= 1.5
    assert abs((trame.oy-31) % 22) <= 1.5 or abs((trame.oy-31) % 22-22) <= 1.5


def test_trame_fft_refuse_une_image_sans_quadrillage():
    alea = np.random.default_rng(3)
    lisse = np.full((160, 240), 90, np.uint8)
    assert trame_fft26b(lisse, (0, 0, 240, 160)) is None
    bruit = alea.integers(0, 255, (160, 240)).astype(np.uint8)
    assert trame_fft26b(bruit, (0, 0, 240, 160)) is None


def test_foulee_verrouille_la_maille_sur_trois_pas_multiples_meme_sans_bords():
    foulee = Foulee26b(1.)
    foulee.noter(24., 0., 100., 60.)
    foulee.noter(-24.4, 0., 76., 60.)
    assert foulee.maille() is None                           # two strides prove nothing
    foulee.noter(0., 48.5, 76., 108.)                        # two tiles at once: a multiple
    tw, th = foulee.maille()
    assert abs(tw-24.2) <= .5 and abs(th-24.2) <= .5
    trame = foulee.trame((10, 10, 250, 190))
    assert trame.source == "stride" and trame.cellule(76., 108.) == trame.cellule(70., 100.)
    x, y = trame.centre(*trame.cellule(76., 108.))
    assert abs(x-76.) <= 1.5 and abs(y-108.) <= 1.5          # the lattice is anchored on the mover
    foulee.noter(31., 0., 107., 108.)                        # a stride that fits no pitch: a glide, not a grid
    assert foulee.maille() is None


def test_deplacement_mesure_le_saut_d_un_objet_sur_fond_plat():
    avant = np.full((120, 200), 40, np.uint8)
    apres = avant.copy()
    avant[50:60, 30:40] = 220
    apres[50:60, 54:64] = 220
    dx, dy, xs, y = deplacement26b(avant, apres, (0, 0, 200, 120))
    assert (dx, dy) == (24., 0.) and sorted(round(x) for x in xs) == [35, 59] and round(y) == 55
    assert deplacement26b(avant, avant, (0, 0, 200, 120)) is None


def test_trame_par_la_foulee_quand_les_murs_n_ont_aucun_bord():
    """Flat walls, no grid lines, one colour: the picture has no lattice; the mover's strides give it."""
    env = MondeTuiles([["........", ".@......", "........", "........"]], tuile=18, marge=(11, 29), quadrillage=False)
    monde = Monde26b()
    rgb = env.image()
    assert trame_fft26b(gris(rgb), env.boite) is None
    for touche in ("ArrowRight", "ArrowRight", "ArrowDown"):
        avant = gris(env.image())
        env.appuyer(touche)
        d = deplacement26b(avant, gris(env.image()), env.boite)
        dr, dc = SENS26B[touche]
        monde.foulee.noter(d[0], d[1], *((max(d[2]), d[3]) if dc else (d[2], max(d[3]))))
    trame = monde.foulee.trame(env.boite)
    assert trame is not None and trame.source == "stride" and abs(trame.tw-18) <= .5
    x, y = trame.centre(*trame.cellule(11+3.5*18, 29+2.5*18))
    assert abs(x-(11+3.5*18)) <= 1. and abs(y-(29+2.5*18)) <= 1.


# ---- beliefs ----

def test_croyance_beta_binomiale_se_corrige_quand_une_porte_s_ouvre():
    croyance = Croyance26b()
    assert croyance.p(("passe", 7)) == .5 and croyance.essais(("passe", 7)) == 0
    croyance.noter(("passe", 7), False)
    assert croyance.p(("passe", 7)) < .5                     # one refusal: believed closed, not known closed
    for _ in range(3):
        croyance.noter(("passe", 7), True)                   # it opened: the count says so, no flag to clear
    assert croyance.p(("passe", 7)) > .5 and croyance.comptes[("passe", 7)] == (3, 4)


def test_tuiles_donnent_le_meme_archetype_aux_memes_dessins():
    env = MondeTuiles([["#####", "#.@.#", "#g.g#", "#####"]])
    trame = trame_fft26b(gris(env.image()), env.boite)
    lecture = Tuiles26b().lire(env.image(), trame)
    r0, c0 = trame.cellule(env.mx+.5*env.T, env.my+.5*env.T)
    t = lambda r, c: int(lecture.types[r0+r, c0+c])
    assert t(0, 0) == t(0, 4) == t(3, 2) and t(1, 1) == t(1, 3) and t(2, 1) == t(2, 3)
    assert len({t(0, 0), t(1, 1), t(1, 2), t(2, 1)}) == 4    # wall, floor, player, gem


# ---- exact solvers ----

def test_bfs_masque_prend_la_cle_avant_la_porte():
    carte = ["#########", "#@..D..>#", "#.#######", "#...k...#", "#########"]
    libre = {(r, c) for r, l in enumerate(carte) for c, x in enumerate(l) if x != "#"}
    voisins = lambda n: [(n[0]+a, n[1]+b) for a, b in ((0, 1), (1, 0), (0, -1), (-1, 0)) if (n[0]+a, n[1]+b) in libre]
    chemin = bfs_masque26b(voisins, (1, 1), {(1, 6)}, items=[(3, 4)], portes={(1, 4): 1})
    assert chemin[0] == (1, 1) and chemin[-1] == (1, 6)
    assert chemin.index((3, 4)) < chemin.index((1, 4))       # down to the key, back up, then through the door
    assert len(chemin)-1 == 15                               # 5 to the key, 5 back, 5 on
    assert bfs_masque26b(voisins, (1, 1), {(1, 6)}, items=[(3, 4)], portes={(1, 4): 2}) is None   # the wrong key
    assert bfs_masque26b(voisins, (1, 1), {(1, 6)}, portes={(1, 4): 1}) is None                   # no key at all
    ouvert = libre | {(2, 7)}                                # a way round the door, shorter than fetching the key
    autour = lambda n: [(n[0]+a, n[1]+b) for a, b in ((0, 1), (1, 0), (0, -1), (-1, 0)) if (n[0]+a, n[1]+b) in ouvert]
    detour = bfs_masque26b(autour, (1, 1), {(1, 6)}, items=[(3, 4)], portes={(1, 4): 1})
    assert (1, 4) not in detour and len(detour)-1 == 11
    assert bfs_masque26b(voisins, (1, 1), {(9, 9)}) is None


def test_bfs_masque_respecte_la_limite_de_noeuds():
    voisins = lambda n: [(n[0]+1, n[1]), (n[0], n[1]+1)]
    debut = time.perf_counter()
    assert bfs_masque26b(voisins, (0, 0), {(-1, -1)}, limite=20000) is None
    assert time.perf_counter()-debut < .5


SOKO4 = ["##########",
         "#@.......#",
         "#.$..$...#",
         "#..##....#",
         "#.$..$.*.#",
         "#....*.*.#",
         "#.....*..#",
         "##########"]


def _soko(carte):
    libre = {(r, c) for r, l in enumerate(carte) for c, x in enumerate(l) if x != "#"}
    caisses = {(r, c) for r, l in enumerate(carte) for c, x in enumerate(l) if x in "$+"}
    cibles = {(r, c) for r, l in enumerate(carte) for c, x in enumerate(l) if x in "*+"}
    joueur = next((r, c) for r, l in enumerate(carte) for c, x in enumerate(l) if x == "@")
    return libre, caisses, cibles, joueur


def _rejouer(carte, pousses):
    libre, caisses, cibles, joueur = _soko(carte)
    solveur = Sokoban26b(libre, cibles, len(carte), len(carte[0]))
    for (r, c), (dr, dc) in pousses:
        zone = solveur.atteint(solveur.bit(*joueur), solveur._masque(caisses))
        assert (r, c) in caisses and zone & solveur.bit(r-dr, c-dc)          # the pusher can get behind it
        assert (r+dr, c+dc) in libre and (r+dr, c+dc) not in caisses
        caisses.remove((r, c))
        caisses.add((r+dr, c+dc))
        joueur = (r, c)
    return caisses == cibles


def test_sokoban_quatre_caisses_resolu_en_moins_de_8_ms_sans_impasse():
    libre, caisses, cibles, joueur = _soko(SOKO4)
    solveur = Sokoban26b(libre, cibles, len(SOKO4), len(SOKO4[0]))
    durees = []
    for _ in range(5):
        debut = time.perf_counter()
        pousses = solveur.resoudre(joueur, caisses, budget_ms=25.)
        durees.append((time.perf_counter()-debut)*1000)
    assert pousses and _rejouer(SOKO4, pousses)
    assert min(durees) < 8., durees
    coins = {(1, 1), (1, 8), (6, 1), (6, 8)}
    morts = solveur._bits_cases(solveur.morts)
    assert coins <= morts and not morts & cibles             # corners are dead squares, goals never are
    assert all((r+dr, c+dc) not in morts for (r, c), (dr, dc) in pousses)


def test_sokoban_coupe_les_gels_2x2_et_les_cases_mortes():
    carte = ["######", "#@...#", "#.$$.#", "#.$..#", "#.***#", "######"]
    libre, caisses, cibles, joueur = _soko(carte)
    solveur = Sokoban26b(libre, cibles, len(carte), len(carte[0]))
    bloc = solveur._masque({(2, 2), (2, 3), (3, 2), (3, 3)})
    assert solveur._gele(solveur.bit(3, 3), bloc)            # four boxes in a square: none will move again
    assert not solveur._gele(solveur.bit(2, 3), solveur._masque(caisses))
    assert solveur.resoudre(joueur, {(1, 4)} | {(2, 2), (3, 2)}) is None     # a box in a corner: refused at once
    assert solveur.noeuds == 0
    pousses = solveur.resoudre(joueur, caisses, budget_ms=50.)
    assert pousses and _rejouer(carte, pousses)


def test_sokoban_rend_la_main_dans_son_budget_quand_il_n_y_a_pas_de_solution():
    carte = ["#########", "#@......#", "#.$.$.$.#", "#.......#", "#.$.$.$.#", "#......*#", "#########"]
    libre, caisses, cibles, joueur = _soko(carte)
    solveur = Sokoban26b(libre, cibles, len(carte), len(carte[0]))
    debut = time.perf_counter()
    solveur.resoudre(joueur, caisses, budget_ms=25.)
    assert (time.perf_counter()-debut)*1000 < 60.


def test_zobrist_distingue_les_etats_et_ignore_ou_se_tient_le_pousseur_dans_sa_zone():
    libre, caisses, cibles, joueur = _soko(SOKO4)
    solveur = Sokoban26b(libre, cibles, len(SOKO4), len(SOKO4[0]))
    m = solveur._masque(caisses)
    zone = solveur.atteint(solveur.bit(*joueur), m)
    ailleurs = solveur.atteint(solveur.bit(6, 8), m)
    assert zone == ailleurs and solveur._cle(m, zone) == solveur._cle(m, ailleurs)
    autre = solveur._masque((caisses-{(2, 2)}) | {(2, 3)})
    assert solveur._cle(autre, solveur.atteint(solveur.bit(*joueur), autre)) != solveur._cle(m, zone)
    assert 0 < solveur._cle(m, zone) < 2**64


# ---- rooms ----

def test_salles_exigent_deux_images_calmes_et_ignorent_le_fondu():
    salles = Salles26b()
    a, b = np.arange(1, 41) % 3+1, np.arange(1, 41) % 4+1
    assert salles.voir(a, 1.) is None and salles.voir(a, 0.) is None      # one still frame is not enough
    assert salles.voir(a, 0.) == 0
    assert salles.voir(a // 2, .8, sortie="right") is None                # the fade: darker, never a room
    assert salles.voir(b // 2, .6) is None
    assert salles.voir(b, .5) is None and salles.voir(b, 0.) is None
    assert salles.voir(b, 0.) == 1 and len(salles.signatures) == 2
    assert salles.aretes[(0, "right")] == [1, OUVERT26B] and salles.transitions == 1
    salles.voir(a, .7, sortie="left")
    salles.voir(a, 0.)
    assert salles.voir(a, 0.) == 0 and len(salles.signatures) == 2        # back in a room already known


def test_salles_typent_les_aretes_et_rouvrent_sur_un_nouvel_objet():
    salles = Salles26b()
    salles.verrouiller(0, "up")
    assert salles.aretes[(0, "up")] == [None, VERROU26B]
    assert salles.frontieres(0, ["up", "down"]) == ["down"]
    salles.rouvrir()                                                      # a new item: worth another try
    assert salles.frontieres(0, ["up", "down"]) == ["up", "down"]
    salles.aretes[(0, "down")] = [1, OUVERT26B]
    salles.sens_unique(0, "down")
    assert salles.graphe()[(0, "down")] == (1, "ONE_WAY")


def test_signature_de_salle_tolere_ce_qui_bouge():
    salles = Salles26b()
    a = np.arange(1, 61) % 3+1
    for _ in range(3):
        salles.voir(a, 0. if _ else 1.)
    b = a.copy()
    b[[5, 17]] = 0                                                        # the player and a thing: masked
    assert salles.chercher(b) == 0
    c = a.copy()
    c[:20] = 9
    assert salles.chercher(c) is None


# ---- micro-environment 1: Sokoban, four boxes, corners and 2x2 freezes ----

def test_micro_env_1_sokoban_quatre_caisses_joue_de_bout_en_bout():
    env = MondeTuiles([SOKO4])
    monde = Monde26b()
    joues, journal = piloter(env, monde, limite=260)
    assert env.gagne, (joues, journal[-8:], dict(monde.compte))
    assert monde.compte["joueur_identifie"] == 1 and monde.compte["sokoban_resolus"] >= 1
    assert monde.compte["pousses"] >= 4
    assert monde.compte["sokoban_ms"] < 25.
    genres = [g for _, g in journal]
    assert genres.count("bloque") <= 6                       # walls are learnt in a few bumps, boxes never jammed


# ---- micro-environment 2: three rooms, a fade, a key and a locked door ----

DONJON3 = [["#######", "#..g..#", "#.@...#", "#.....#", "#######"],
           ["#######", "#.....#", "#..k..#", "#.....#", "#######"],
           ["#######", "#....>#", "#.....#", "#.....#", "#######"]]


def _donjon3():
    salles = [[list(l) for l in s] for s in DONJON3]
    salles[0][2][6] = "."                                    # room 1: an opening on the right
    salles[1][2][0] = "."                                    # room 2: openings on the left and at the bottom
    salles[1][4][3] = "D"                                    # the bottom one is a locked door
    salles[2][0][3] = "."                                    # room 3: an opening at the top
    env = MondeTuiles(["".join(l) for l in s] for s in salles)
    env.portails = {(0, (2, 6), (0, 1)): (1, (2, 0)), (1, (2, 0), (0, -1)): (0, (2, 6)),
                    (1, (4, 3), (1, 0)): (2, (0, 3)), (2, (0, 3), (-1, 0)): (1, (4, 3))}
    return env


def test_micro_env_2_donjon_trois_salles_cle_porte_et_fondu():
    env = _donjon3()
    monde = Monde26b()
    joues, journal = piloter(env, monde, limite=400)
    assert env.gagne, (joues, journal[-10:], dict(monde.compte), monde.salles.graphe())
    assert len(monde.salles.signatures) == 3                 # the two frames of each fade made no room
    assert monde.salles.transitions >= 2 and monde.compte["ramasses"] >= 2
    aretes = monde.salles.graphe()
    assert sum(1 for v in aretes.values() if v[0] is not None and v[1] == OUVERT26B) >= 2
    assert env.cles == 0 and env.points == 1                 # the key was used on the door, the gem was taken
    assert any(g == "bloque" for _, g in journal)            # the door refused before the key was carried


# ---- micro-environment 5: a corridor with a mobile enemy ----

def test_micro_env_5_couloir_avec_ennemi_un_pas_a_la_fois_et_replanification():
    env = MondeTuiles([["###########", "#@.......g#", "#.#######.#", "#...m.....#", "###########"]])
    env.patrouille = {(0, 3, 4): (0, 1)}
    monde = Monde26b()
    joues, journal = piloter(env, monde, limite=120)
    assert env.points == 1, (joues, journal[-8:], dict(monde.compte))
    assert monde.mobiles and monde.compte["troncons_prudents"] >= 1
    assert env.vies == 3                                     # never touched by the patroller, nor walked into it
    durees = []
    for _ in range(20):
        debut = time.perf_counter()
        monde._plan_exploration(TOUCHES)
        durees.append((time.perf_counter()-debut)*1000)
    assert sorted(durees)[len(durees)//2] < 1., durees       # a local re-plan costs under a millisecond


# ---- the sandbox ----

from hashlib import sha256
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace

from agent.controle26 import Ordre26
from agent.phase21 import Op21
from agent.phase26b import BAN26B, AgentPhase26B, Mandataire26b
from agent.repl26 import (Archive26b, Bac26b, Chien26b, Cwm26b, Economie26b, Garde26b, Horizon26b, OutilsSession26b,
                          Recette26b, Tampon26b, Telemetrie26b, UnCoup26b, delta_f1_26b, valider_ast26b)
from tests.test_phase26a import jpeg

RACINE = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("code", [
    "import os", "from os import system", "result = __import__('os')", "result = open('x')",
    "result = state.__class__", "result = eval('1')", "result = exec('1')", "result = getattr(state, 'x')",
    "result = (1).__class__.__mro__", "result = 'a{0.__class__}'.format(1)", "with state: pass",
    "try:\n    x = 1\nexcept Exception:\n    x = 2", "result = '__builtins__'", "def f(:"])
def test_validateur_ast_refuse_ce_qui_sort_du_bac(code):
    with pytest.raises(ValueError):
        valider_ast26b(code)


def test_validateur_ast_accepte_un_script_court_avec_les_primitives():
    valider_ast26b("chemin = grid_bfs(state['player'], [1, 3])\nresult = 'tap ArrowRight' if chemin else 'wait 200'")
    valider_ast26b("def simulate(state, action):\n    return [[v+1 for v in ligne] for ligne in state]")
    with pytest.raises(ValueError):
        valider_ast26b("x = 1\n"*60)


@pytest.fixture
def bac():
    b = Bac26b()
    assert b.demarrer()
    yield b
    b.fermer()


def test_bac_execute_un_script_dans_un_autre_processus_avec_les_primitives(bac):
    etat = {"free": [[0, 0], [0, 1], [0, 2], [1, 2]], "player": [0, 0],
            "upgrades": [{"id": "a", "cost": 100, "rate_gain": 2.}, {"id": "b", "cost": 100, "rate_gain": .1}],
            "entities": [{"id": 1, "kind": "thing", "color": "red"}, {"id": 2, "kind": "you", "color": None}]}
    ok, pas = bac.executer("result = grid_bfs(state['player'], [1, 2])", etat)
    assert ok and pas == [[0, 1], [0, 1], [1, 0]]
    ok, offres = bac.executer("result = rank_upgrades(100)", etat)
    assert ok and offres == ["a"]                            # b would take 1000 s to pay back: cut
    ok, moi = bac.executer("result = [e['id'] for e in find_entities('you')]", etat)
    assert ok and moi == [2]
    ok, pousse = bac.executer("result = simulate_push([0, 0], [[0, 1]], [0, 1])", etat)
    assert ok and pousse == [[0, 1], [[0, 2]]]
    assert bac.proc.pid != __import__("os").getpid() and bac.compte["executes"] == 4
    ok, raison = bac.executer("result = 1/0", etat)
    assert not ok and "ZeroDivisionError" in raison
    ok, raison = bac.executer("import os", etat)
    assert not ok and bac.compte["refuses"] == 1            # refused here: it never reached the other process


def test_bac_tue_et_relance_un_script_qui_depasse_250_ms(bac):
    premier = bac.proc.pid
    debut = time.perf_counter()
    ok, raison = bac.executer("x = 0\nwhile True:\n    x += 1", {})
    duree = time.perf_counter()-debut
    assert not ok and raison == "timeout" and bac.compte["tues"] == 1
    assert .25 <= duree < 8.                                 # 250 ms of patience, then the kill and a new start
    assert bac.vivant() and bac.proc.pid != premier and bac.compte["demarrages"] == 2
    ok, resultat = bac.executer("result = 6*7", {})
    assert ok and resultat == 42                             # the next script finds a fresh interpreter


def test_bac_plafonne_la_memoire_la_ou_le_systeme_le_permet(bac):
    if bac.rlimit is None:
        pytest.skip("this system has no RLIMIT_AS: the limit is set on the bench and on Kaggle (Linux)")
    assert bac.rlimit == 512*1024*1024
    ok, raison = bac.executer("x = [0]*200000000\nresult = len(x)", {})
    assert not ok and ("MemoryError" in raison or raison in ("sandbox died", "timeout"))
    ok, resultat = bac.executer("result = 1", {})
    assert ok and resultat == 1


def test_cache_d_outils_rejoue_un_script_valide_sans_le_modele(bac):
    outils = OutilsSession26b(bac)
    cle = ("discret", 3, "open the gate")
    etat = {"free": [[0, 0], [0, 1]], "player": [0, 0]}
    assert outils.apprendre(cle, "result = 'tap ArrowRight' if grid_bfs(state['player'], [0, 1]) else None", etat) \
        == "tap ArrowRight"
    assert outils.rejouer(cle, etat) == "tap ArrowRight" and outils.compte["rejoues"] == 1
    assert outils.rejouer(("discret", 4, "open the gate"), etat) is None     # another room: no script
    assert outils.rejouer(cle, {"free": [[0, 0]], "player": [0, 0]}) is None  # it answers nothing now: dropped
    assert cle not in outils.scripts
    assert outils.apprendre(cle, "result = open('x')", etat) is None


# ---- micro-environment 4: a board with no player ----

def _lights(etat, action):
    r0, c0 = action
    return [[v ^ int(abs(r-r0)+abs(c-c0) <= 1) for c, v in enumerate(ligne)] for r, ligne in enumerate(etat)]


def _transitions_lights(n=30, graine=4):
    alea = np.random.default_rng(graine)
    etat = alea.integers(0, 2, (5, 5)).tolist()
    liste = []
    for _ in range(n):
        action = (int(alea.integers(0, 5)), int(alea.integers(0, 5)))
        suite = _lights(etat, action)
        liste.append((etat, action, suite))
        etat = suite
    return liste


def test_micro_env_4_cwm_valide_sur_les_cases_changees_et_rejette_l_identite():
    transitions = _transitions_lights()
    identite = lambda etat, action: etat
    accord_plateau = np.mean([(np.asarray(identite(a, k)) == np.asarray(b)).mean() for a, k, b in transitions])
    assert accord_plateau >= .8                              # judged on the whole board, doing nothing looks right
    assert delta_f1_26b(transitions, identite) == 0.         # judged on what changed, it predicts nothing
    assert delta_f1_26b(transitions, _lights) == 1.
    cwm = Cwm26b()
    for a, k, b in transitions:
        cwm.noter(a, k, b, gain=1.)
    assert not cwm.proposer(identite) and cwm.simuler is None and cwm.compte["rejetes"] == 1
    seul = lambda etat, action: [[v ^ int((r, c) == tuple(action)) for c, v in enumerate(l)]
                                 for r, l in enumerate(etat)]
    assert .2 < delta_f1_26b(transitions, seul) < .85
    assert not cwm.proposer(seul)                            # it toggles the pressed cell only: not enough
    exemples = cwm.contre_exemples(seul)
    assert len(exemples) == 3 and exemples[0][2] != seul(exemples[0][0], exemples[0][1])
    assert cwm.proposer(_lights, rustine=True) and cwm.f1 == 1.          # one targeted patch is allowed
    assert not cwm.proposer(_lights, rustine=True) and cwm.compte["rustines_refusees"] == 1   # not a second
    etat = transitions[-1][2]
    actions = [(r, c) for r in range(5) for c in range(5)]
    debut = time.perf_counter()
    choix = cwm.planifier(etat, actions, profondeur=1, budget_ms=5.)
    assert choix in actions and (time.perf_counter()-debut)*1000 < 30.


def test_micro_env_4_simulateur_ecrit_en_texte_valide_dans_le_bac(bac):
    transitions = _transitions_lights(12)
    code = ("def simulate(state, action):\n    return [[v ^ int(abs(r-action[0])+abs(c-action[1]) <= 1) "
            "for c, v in enumerate(ligne)] for r, ligne in enumerate(state)]")
    valider_ast26b(code)
    ok, predits = bac.executer(code, appel="simulate", arguments=[[a, list(k)] for a, k, _ in transitions])
    assert ok and len(predits) == 12
    table = {(str(a), k): p for (a, k, _), p in zip(transitions, predits)}
    assert delta_f1_26b(transitions, lambda e, k: table[(str(e), k)]) == 1.
    piege = "def simulate(state, action):\n    return state"
    ok, predits = bac.executer(piege, appel="simulate", arguments=[[a, list(k)] for a, k, _ in transitions])
    table = {(str(a), k): p for (a, k, _), p in zip(transitions, predits)}
    assert ok and delta_f1_26b(transitions, lambda e, k: table[(str(e), k)]) == 0.


def _glisser(etat, touche):
    """A sliding board: tiles go as far as they can the way of the key, equal neighbours merge once."""
    grille = np.asarray(etat)
    tourne = {"ArrowLeft": 0, "ArrowUp": 1, "ArrowRight": 2, "ArrowDown": 3}[touche]
    g = np.rot90(grille, tourne)
    sortie = np.zeros_like(g)
    gain = 0
    for i, ligne in enumerate(g):
        pleines, fusion = [v for v in ligne if v], []
        while pleines:
            if len(pleines) >= 2 and pleines[0] == pleines[1]:
                fusion.append(pleines[0]+1)
                gain += 1
                pleines = pleines[2:]
            else:
                fusion.append(pleines.pop(0))
        sortie[i, :len(fusion)] = fusion
    return np.rot90(sortie, -tourne).tolist(), gain


def test_micro_env_4_repli_un_coup_sans_simulateur_sur_un_plateau_glissant():
    alea = np.random.default_rng(8)
    etat = [[1, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0], [3, 0, 0, 0]]     # everything sits against the left wall
    uncoup = UnCoup26b()
    for _ in range(3):
        for touche in TOUCHES:
            suite, gain = _glisser(etat, touche)
            uncoup.noter(touche, gain, suite != etat)
    assert uncoup.stats["ArrowLeft"][2] == 0                 # pushing left never changed anything
    choix = [uncoup.choisir(TOUCHES) for _ in range(8)]
    assert "ArrowLeft" not in choix                          # twice without effect: never proposed again
    assert uncoup.stats["ArrowUp"][1] > 0 and uncoup.choisir(TOUCHES) in ("ArrowUp", "ArrowDown")   # what merges
    cwm = Cwm26b()
    plateau = alea.integers(0, 3, (4, 4)).tolist()
    for i in range(24):
        touche = TOUCHES[i % 4]
        suite, gain = _glisser(plateau, touche)
        cwm.noter(plateau, touche, suite, gain)
        plateau = suite if suite != plateau else alea.integers(0, 3, (4, 4)).tolist()
    assert cwm.proposer(lambda e, k: _glisser(e, k)[0]) and cwm.f1 == 1.
    assert cwm.planifier(etat, TOUCHES) in ("ArrowUp", "ArrowDown", "ArrowRight")   # never the move that does nothing
    cwm.simuler = lambda e, k: e                             # the world stops obeying the simulator:
    for i in range(8):                                       # its delta-F1 is read again and it is revoked
        suite, gain = _glisser(plateau, TOUCHES[i % 4])
        cwm.noter(plateau, TOUCHES[i % 4], suite, gain)
        plateau = suite
    assert cwm.simuler is None and cwm.compte["revoques"] == 1
    assert cwm.planifier(etat, TOUCHES) is None              # no simulator: the one-move fallback plays


# ---- micro-environment 3: crafting with a full bag, the transaction guard, the payback cut ----

class Atelier:
    """Wood is gathered up to 3; the bench turns 2 wood into a plank (+5), a plank and 2 ore into a gear
    (+15); a tool costs 100 points and raises what a plank gives."""

    def __init__(self):
        self.wood = self.ore = self.plank = self.gear = self.score = 0
        self.bonus = 0

    def ramasser(self, quoi):
        setattr(self, quoi, min(3, getattr(self, quoi)+1))

    def cliquer(self, case):
        if case == "plank" and self.wood >= 2:
            self.wood, self.plank, self.score = self.wood-2, self.plank+1, self.score+5+self.bonus
        elif case == "gear" and self.plank >= 1 and self.ore >= 2:
            self.plank, self.ore, self.gear, self.score = self.plank-1, self.ore-2, self.gear+1, self.score+15
        elif case == "tool" and self.score >= 100:
            self.score, self.bonus = self.score-100, self.bonus+5

    def hud(self):
        return {"wood": (self.wood, 3), "ore": (self.ore, 3), "plank": (self.plank, None),
                "gear": (self.gear, None), "score": (self.score, None)}

    def valeurs(self):
        return {k: v for k, (v, _) in self.hud().items()}


def test_micro_env_3_sac_plein_garde_de_transaction_et_chainage():
    jeu, eco, garde = Atelier(), Economie26b(revenu="score"), Garde26b()
    version = 0
    for t in range(3):
        jeu.ramasser("wood")
        eco.lire(jeu.hud(), float(t))
    assert eco.pleins() == ["wood"]                          # 3/3 read off the HUD: INVENTORY_FULL
    jeu.ramasser("wood")
    assert jeu.wood == 3                                     # gathering more does nothing: the agent is told so
    # a click that works: snapshot, click, 250 ms, the delta is the recipe
    garde.ouvrir(("plank", ()), jeu.valeurs(), 3., lieu=(500, 900))
    jeu.cliquer("plank")
    assert garde.juger(jeu.valeurs(), True, 3.1, version, eco) is None      # the 250 ms are not over
    verdict, recette = garde.juger(jeu.valeurs(), True, 3.3, version, eco)
    assert verdict == "effet" and recette.cout == {"wood": 2} and recette.gain == {"plank": 1, "score": 5}
    assert recette.lieu == (500, 900)
    version += 1                                             # the bag changed
    # the same click with one wood left: nothing changes, the signature dies until the bag changes
    garde.ouvrir(("plank", ()), jeu.valeurs(), 4., None)
    jeu.cliquer("plank")
    assert garde.juger(jeu.valeurs(), False, 4.3, version, eco) == ("morte", None)
    assert garde.morte(("plank", ()), version) and not garde.morte(("plank", ()), version+1)
    # ready again only when two reads in a row show the ingredients
    eco.lire(jeu.hud(), 5.)
    jeu.ramasser("wood")
    eco.lire(jeu.hud(), 6.)
    assert not eco.pret(("plank", ()))                       # 2 wood read once
    eco.lire(jeu.hud(), 7.)
    assert eco.pret(("plank", ()))                           # read twice: the transaction may be made again
    # backward chaining: a gear needs a plank, a plank needs wood
    for _ in range(2):
        jeu.ramasser("ore")
    avant = jeu.valeurs()
    jeu.cliquer("gear")
    eco.transaction(("gear", ()), avant, jeu.valeurs(), 8.)
    assert eco.recettes[("gear", ())].cout == {"plank": 1, "ore": 2}
    eco.lire(jeu.hud(), 9.)
    assert eco.chainage("plank") == [("plank", ())]
    eco.recettes[("lens", ())] = Recette26b(cout={"gear": 2.}, gain={"lens": 1.}, n=1)
    assert eco.chainage("lens") == [("plank", ()), ("gear", ()), ("lens", ())]   # what is missing first
    assert garde.compte == {"ouvertes": 2, "effets": 1, "mortes": 1}


def test_micro_env_3_coupure_payback_roi_en_fin_de_partie():
    eco = Economie26b(revenu="score")
    for t in range(21):                                      # one point a second before the purchase
        eco.lire({"score": (200.+t, None)}, float(t))
    recette = eco.transaction(("tool", ()), {"score": 220.}, {"score": 120.}, 20.)
    assert recette.cout == {"score": 100.} and abs(recette.taux_avant-1.) < .05
    assert eco.retour(("tool", ())) is None
    assert eco.rentable(("tool", ()), 400.) and not eco.rentable(("tool", ()), 20.)   # unknown: one try, with time
    for k in range(1, 13):                                   # one and a half a second after it
        eco.lire({"score": (120.+1.5*k, None)}, 20.+k)
    eco.mesurer(32.)
    assert abs(eco.retour(("tool", ()))-200.) < 12.          # 100 points at +0.5 a second: 200 s to pay back
    assert eco.rentable(("tool", ()), 568.)                  # early in a ten-minute game: bought again
    assert not eco.rentable(("tool", ()), 120.)              # two minutes left: 200 s > 0.7 x 120 s, cut
    eco.recettes[("dud", ())] = Recette26b(cout={"score": 50.}, n=1, taux_avant=1., taux_apres=1., t=0.)
    assert eco.retour(("dud", ())) == float("inf") and not eco.rentable(("dud", ()), 600.)


def test_recette_qui_ne_redonne_rien_deux_fois_n_est_plus_rejouee():
    eco = Economie26b(revenu="score")
    for t in range(3):
        eco.lire({"score": (10., None), "wood": (3., 3)}, float(t))
    assert eco.transaction(("slot", ()), {"score": 10., "wood": 3.}, {"score": 10., "wood": 2.}, 3.) is None
    assert not eco.recettes                                  # it only cost: not a recipe
    recette = eco.transaction(("slot", ()), {"score": 10., "wood": 3.}, {"score": 15., "wood": 1.}, 4.)
    assert recette.cout == {"wood": 2.} and recette.gain == {"score": 5.} and eco.pret(("slot", ()))
    assert eco.transaction(("slot", ()), {"score": 15., "wood": 3.}, {"score": 15., "wood": 3.}, 5.) is None
    assert eco.pret(("slot", ()))                            # one failure: tried once more
    eco.transaction(("slot", ()), {"score": 15., "wood": 3.}, {"score": 15., "wood": 3.}, 6.)
    assert not eco.pret(("slot", ())) and recette.echecs == 2    # two in a row: never replayed by itself again
    eco.transaction(("slot", ()), {"score": 15., "wood": 3.}, {"score": 20., "wood": 1.}, 7.)
    assert eco.pret(("slot", ())) and recette.echecs == 0    # it gave again (the model did it right): trusted


# ---- the archive, the watchdog, the horizon, the telemetry ----

def test_archive_bornee_a_500_etats_et_nouveaute():
    archive = Archive26b(taille=5)
    assert all(archive.voir(k, k, float(k)) for k in range(5))
    assert not archive.voir(2, 9., 6.) and archive.cellules[2][:2] == [2, 9.]
    for _ in range(4):
        archive.voir(0, 0., 7.)
    assert archive.voir(99, 1., 8.) and len(archive.cellules) == 5 and 0 not in archive.cellules   # the stalest left
    assert archive.nouveaute(1234) == 1. and archive.nouveaute(2) < archive.nouveaute(99)
    assert Archive26b().taille == 500


def test_chien_de_garde_trois_niveaux_une_alerte_par_niveau():
    chien = Chien26b()
    chien.battre(0., True)
    assert [chien.alerte(t) for t in (5., 12., 13., 30., 45., 60., 61.)] == [0, 1, 0, 2, 0, 3, 0]
    chien.battre(62., True)
    assert chien.niveau(70.) == 0 and chien.alerte(74.5) == 1


def test_horizon_plus_prudent_quand_une_vie_est_longue_a_refaire():
    horizon = Horizon26b()
    assert horizon.prudence(10.) == .5
    horizon.naissance(0., 0)
    horizon.mort(120., 40)
    assert horizon.prudence(130.) < .3 and horizon.prudence(540.) == 1.


def test_telemetrie_silencieuse_lignes_a_5_s_fenetres_de_mort_et_empreintes():
    tampon = Tampon26b()
    try:
        telemetrie = Telemetrie26b(tampon)
        piste = lambda i, x: SimpleNamespace(id=i, x=x, y=50., vx=20., vy=0., perdu=0, texte=False, decor=False,
                                             aire=100., vitesse=20.)
        for k in range(200):
            t = k*.05
            traits = Telemetrie26b.traits([piste(1, 10.+k), piste(2, 300.)], 1, 400, 250)
            telemetrie.noter(t, traits, "TO E2", score=float(k//20))
            telemetrie.empreinte(t, (1., 0., 0., 0., .25))
            if k == 150:
                telemetrie.mort(t)
        assert traits.shape == (20,) and traits[18] == 1. and traits[16] == 2.
        assert len(telemetrie.lignes) == 100 and telemetrie.lignes[0][2] == 5.       # +5 points five seconds later
        assert telemetrie.lignes[0][3] is True and telemetrie.lignes[60][3] is False  # died within its 5 s
        assert len(telemetrie.morts) == 1 and telemetrie.morts[0].shape == (16, 20)   # 0.8 s before the death
        assert telemetrie.morts[0].nbytes <= 2048
        assert telemetrie.empreintes == {8: (1., 0., 0., 0., .25)} and 30 not in telemetrie.empreintes
        bilan = telemetrie.bilan()
        assert bilan["lignes"] == 100 and bilan["fenetres_mort"] == 1 and 0 < bilan["survie_5s"] < 1
        assert np.array_equal(tampon.dernieres(1)[0], traits)
    finally:
        tampon.fermer()
    assert tampon.table is None and tampon.partage is None


# ---- the agent: tiers, the platform guard, episodes, the prefix ----

class FauxModele:
    def __init__(self, reponse="hold ArrowRight 300"):
        self.reponse, self.appels = reponse, []

    def demander(self, messages, role, t, **options):
        self.appels.append((role, t))
        if role == "coach":
            return "STATE: playing\nPLAN: Reach what scores.", False, (None, None)
        return self.reponse, False, (None, None)


def _obs26b(t, image, *, keys=(), left=0., souris=False):
    data = jpeg(image, 95)
    controles = "Arrow keys move one tile." + (" Click the buttons with the mouse." if souris else "")
    return SimpleNamespace(image=data, elapsed_s=t, program_left_s=left, held={"keys": list(keys), "buttons": []},
                           last_action={"ok": True}, frames=[(round(t-.05*k, 2), data) for k in (3, 2, 1, 0)],
                           frame=None, info={"width": image.shape[1], "height": image.shape[0], "fps": 20,
                                             "grid_frames": 4, "controls": controles,
                                             "description": "Collect what scores and avoid what hurts."})


def _agent26b(env, *, outils=False, souris=False, reponse="hold ArrowRight 300"):
    modele = FauxModele(reponse)
    agent = AgentPhase26B(modele, outils26b=outils)
    agent.step(_obs26b(0., env.image(), souris=souris), [])
    fil = agent.job.fil
    if fil is not None:
        fil.join(5)
    agent.job.prendre()
    agent.hud.du = lambda *a, **k: False                     # no OCR in these tests: the loop alone is under test
    agent.sondes.proposer = lambda *a, **k: None
    agent.etat, agent.jeu_t, agent.retour_t = "playing", 0., 0.
    return agent, modele


def _jouer26b(agent, env, ticks, t0=.2):
    actions = []
    for k in range(ticks):
        t = round(t0+.2*k, 2)
        action = agent.step(_obs26b(t, env.image()), [])
        actions.append(action)
        if action.tool == "press_key":
            env.appuyer(action.params["key"])
    return actions


def test_agent_traverse_un_monde_de_tuiles_sans_appeler_le_modele():
    env = MondeTuiles([["##########", "#@......g#", "#.######.#", "#g......g#", "##########"]], tuile=24,
                      marge=(16, 40))
    agent, modele = _agent26b(env)
    try:
        actions = _jouer26b(agent, env, 150)
        assert env.points == 3, (env.points, dict(agent.statistiques), dict(agent.monde.compte))
        assert agent.statistiques["exceptions"] == 0
        assert agent.statistiques["grille_pas"] >= 12 and agent.monde.joueur is not None
        marche = [a for a in actions if a.meta.get("phase26") == "route"]
        assert len(marche) >= 12 and agent.paliers["P3"] >= 12
        debut, fin = actions.index(marche[0]), actions.index(marche[-1])
        appels = [t for role, t in modele.appels if role == "actor" and .2+.2*debut < t < .2+.2*fin]
        assert len(appels) <= 1, appels                      # no request while a safe path existed
        assert all(a.tool in ("press_key", "skip") for a in actions[debut:fin+1])
        bilan = agent.bilan26()
        assert bilan["grille26b"]["trame"]["source"].startswith("fft") and bilan["grille26b"]["joueur"]
        assert bilan["telemetrie26b"]["lignes"] > 0 and bilan["telemetrie26b"]["empreintes"].get(8)
        assert bilan["paliers26b"]["P3"] >= 12 and bilan["outils26b"] is None
        contrats = agent.contrats(30.)
        assert contrats["grille"].types is agent.monde.lecture.types           # a view, not a copy
        assert contrats["pistes"].pistes is agent.vision.suivi.pistes
        assert contrats["regles"].comptes is agent.monde.croyance.comptes
    finally:
        agent.fermer(1.)


def test_arbitrage_cinq_paliers_et_hysterese_d_une_seconde():
    env = MondeTuiles([["#####", "#@..#", "#####"]], tuile=24, marge=(16, 40))
    agent, _ = _agent26b(env)
    try:
        assert agent._prendre("P3", 10.) and agent.palier == "P3"
        assert not agent._prendre("P5", 10.4) and agent.palier == "P3"       # the model waits a second after P3
        assert not agent._prendre("P4", 10.8)
        assert agent._prendre("P2", 10.5) and agent.palier == "P2"           # a higher tier never waits
        assert not agent._prendre("P3", 11.2) and agent._prendre("P3", 11.6)
        assert agent._prendre("P5", 12.7) and agent.palier == "P5"
        agent.palier, agent.palier_t = "P1", 13.                             # the interrupt guard holds nothing
        assert agent._prendre("P5", 13.1)
        ordre = Ordre26(brut=(Op21("appui", touches=("ArrowRight",)),), texte="tap ArrowRight")
        agent.palier, agent.palier_t = "P3", 20.
        assert agent._palier_modele(20.5, ordre) is None and agent._palier_modele(21.1, ordre) is ordre
        assert agent.statistiques["paliers_retenus"] >= 4
    finally:
        agent.fermer(1.)


def test_garde_fou_balistique_garde_la_touche_horizontale_pendant_l_arc():
    env = MondeTuiles([["#####", "#@..#", "#####"]], tuile=24, marge=(16, 40))
    agent, _ = _agent26b(env)
    try:
        agent.dernier_t = 5.
        agent.vision.gravite = SimpleNamespace(g=900.)
        agent.tenues, agent.arc_t = ("ArrowRight",), 4.95
        etapes = [{"keys": [], "duration_frames": 2}, {"keys": ["Space"], "duration_frames": 3}]
        action = agent._sequence(etapes, "verbe", "TO E3")
        assert [s["keys"] for s in action.params["steps"]] == [["ArrowRight"], ["Space", "ArrowRight"]]
        assert agent.statistiques["arcs_proteges"] == 2
        virage = agent._sequence([{"keys": ["ArrowLeft"], "duration_frames": 5}], "verbe", "TO E3")
        assert virage.params["steps"][0]["keys"] == ["ArrowLeft"]             # steering is not forbidden, dropping is
        agent.arc_t = 4.                                                      # landed a second ago: no guard
        au_sol = agent._sequence([{"keys": [], "duration_frames": 5}], "verbe", "AVOID")
        assert au_sol.params["steps"][0]["keys"] == []
        agent.arc_t = 4.95
        brut = agent._garder_arc([Op21("appui", touches=("Space",)), Op21("attendre", ms=200)], 5.)
        assert [(o.nom, o.touches, o.ms) for o in brut] == [("tenir", ("ArrowRight", "Space"), 150),
                                                             ("tenir", ("ArrowRight",), 200)]
        agent.arc_t = 4.                                                      # on the ground: nothing is touched
        assert agent._garder_arc([Op21("appui", touches=("Space",))], 5.)[0].nom == "appui"
        # without a measured gravity, rising or falling with no up or down key held is being in the air
        agent.vision.gravite, agent.jeu_continu = SimpleNamespace(g=None), True
        saut = SimpleNamespace(id=7, perdu=0, vy=-120., vx=40.)
        agent._noter_arc(5.2, saut)
        assert agent.arc_t == 5.2 and agent._en_arc(5.25)
        agent.tenues, agent.arc_t = ("ArrowUp",), 0.                          # climbing under a held key is not
        agent._noter_arc(5.4, saut)
        assert agent.arc_t == 0.
        agent.tenues, agent.jeu_continu = ("ArrowRight",), False              # nor is anything in a tile world
        agent._noter_arc(5.6, saut)
        assert agent.arc_t == 0.
    finally:
        agent.fermer(1.)


def test_controle_continu_prouve_le_temps_reel_sauf_dans_un_monde_de_tuiles():
    env = MondeTuiles([["#####", "#@..#", "#####"]], tuile=24, marge=(16, 40))
    agent, _ = _agent26b(env)
    try:
        assert not agent._temps_reel(1.)
        agent.causal.jugement = SimpleNamespace(r2=.9, piste=1)               # the keys were seen to glide a thing
        agent.monde.trame = Trame26b(24., 24., 16., 40., 3, 5, "fft")         # the picture shows a lattice
        agent._percevoir(_obs26b(1.1, env.image()), 1.1, 22)
        assert not agent._temps_reel(1.1)                                     # the tile world has not probed yet
        agent.monde.sondes = 8                                                # it did, and found nobody to jump
        agent._percevoir(_obs26b(1.2, env.image()), 1.2, 24)
        assert agent._temps_reel(1.2) and agent.statistiques["temps_reel_par_controle"] == 1
        agent.causal.jugement, agent.continu_jusque = None, -1.               # the player died and is looked for
        agent._percevoir(_obs26b(1.3, env.image()), 1.3, 26)
        assert agent._temps_reel(1.3)                                         # proven once: the game stays real time
        agent.causal.jugement = SimpleNamespace(r2=.9, piste=1)
        agent.continu_jusque = -1.
        agent.monde.look_joueur = np.zeros(3, np.float32)                     # but here they jump it tile by tile
        agent._percevoir(_obs26b(1.4, env.image()), 1.4, 28)
        assert not agent._temps_reel(1.4)
    finally:
        agent.fermer(1.)


def test_episodes_successifs_rien_ne_passe_de_l_un_a_l_autre():
    env = MondeTuiles([["########", "#@....g#", "########"]], tuile=24, marge=(16, 40))
    agent, modele = _agent26b(env)
    try:
        _jouer26b(agent, env, 40)
        uid, tampon = agent.episode_uid, agent.tampon
        assert agent.monde.look_joueur is not None and agent.monde.croyance.comptes
        agent.client.dernier_coach, agent.client.coach_n = "TOOL: 'tap ArrowLeft'", agent.client.coach_n+1
        autre = MondeTuiles([["########", "#g....@#", "########"]], tuile=24, marge=(16, 40))
        agent.step(_obs26b(0., autre.image()), [])                            # the clock went back: a new game
        assert agent.episode_uid == uid+1 and agent.tampon is tampon          # the ring is kept, its reader is new
        assert agent.monde.look_joueur is None and not agent.monde.croyance.comptes
        assert not agent.economie.recettes and not agent.garde.mortes and not agent.archive.cellules
        assert agent.coach_lu == agent.client.coach_n                         # a late reply of the old game is void
        assert len(agent.telemetrie.lignes) == 0 and sum(agent.paliers.values()) <= 1
    finally:
        agent.fermer(1.)
    assert agent.tampon is None


def test_prefixe_sha256_stable_quand_les_faits_de_tuiles_changent():
    env = MondeTuiles([["########", "#@....g#", "########"]], tuile=24, marge=(16, 40))
    agent, _ = _agent26b(env, souris=True)
    try:
        m1, _ = agent._messages(jpeg(env.image(), 95), 1.)
        _jouer26b(agent, env, 12)
        agent.economie.recettes[(("xy", 4, 4), ())] = Recette26b(cout={"wood": 2.}, gain={"score": 5.}, n=1)
        m2, _ = agent._messages(jpeg(env.image(), 95), 3.6)
        tete = lambda m: sha256(m[0]["content"].encode()).hexdigest()
        assert tete(m1) == tete(m2)                                           # the system prompt never moves
        assert "USE 1 #3" in m1[0]["content"]
        t2 = m2[1]["content"][0]["text"]
        assert "WORKED 1x" in t2 and "TILES:" in t2
        assert "WORKED" not in t2[:t2.index("MEASURED NOW:")] and "TILES" not in t2[:t2.index("MEASURED NOW:")]
        assert m2[1]["content"][-1]["type"] == "image_url" and len(m2[1]["content"]) == 2    # one picture, last
    finally:
        agent.fermer(1.)


def test_verbe_use_traduit_en_pointeur_et_touche_puis_juge_par_la_garde():
    env = MondeTuiles([["#####", "#@..#", "#####"]], tuile=24, marge=(16, 40))
    agent, _ = _agent26b(env, souris=True)
    try:
        agent.marques = {3: ((412, 804), ("sig", 3))}
        assert agent.traduire26b("USE 1 #3") == "aim 412 804; tap 1"
        assert agent.traduire26b("TO E4; USE 2 #9") == "TO E4; "              # an unknown mark is not clicked
        ops = [Op21("viser", xy=(412, 804), ms=0), Op21("appui", touches=("1",))]
        assert agent._signature_transaction(ops) == (("sig", 3), ("1",))
        assert agent._signature_transaction([Op21("clic", xy=(100, 100), boutons=("left",))]) == (("xy", 4, 4), ())
        assert agent._signature_transaction([Op21("appui", touches=("1",))]) is None
        agent._envoyer_brut(ops, _obs26b(2., env.image()), 2., "actor")
        assert agent.garde.ouverte[0] == (("sig", 3), ("1",))
        for k in range(3):                                                    # nothing changes on screen
            agent.step(_obs26b(2.2+.2*k, env.image()), [])
        assert agent.garde.morte((("sig", 3), ("1",)), agent.version_inv)
        assert agent.statistiques["transactions_morte"] == 1
    finally:
        agent.fermer(1.)


def test_mandataire_epargne_l_acteur_pendant_le_stratege_sous_un_verbe():
    modele = FauxModele("TO E3")
    agent = SimpleNamespace(pilote=SimpleNamespace(actif=True, ordre=SimpleNamespace(texte="TO E7")),
                            temps_reel_vu=True, traduire26b=lambda x: x)
    mandataire = Mandataire26b(modele, agent)
    assert mandataire.demander([], "actor", 1., jetons=24)[0] == "TO E3" and len(modele.appels) == 1
    mandataire.coach = 1                                                      # the strategist's request is flying
    assert mandataire.demander([], "actor", 1.2, jetons=24)[0] == "TO E7"     # the verb goes on, no second request
    assert len(modele.appels) == 1 and mandataire.compte["acteur_epargnes"] == 1
    agent.pilote.actif = False                                                # no verb: the actor must be asked
    assert mandataire.demander([], "actor", 1.4, jetons=24)[0] == "TO E3" and mandataire.compte["chevauchements"] == 1
    mandataire.coach = 0
    mandataire.demander([], "coach", 2., jetons=200)
    assert mandataire.dernier_coach.startswith("STATE:") and mandataire.coach_n == 1 and mandataire.coach == 0


# ---- hygiene ----

def test_aucune_chaine_des_quatorze_jeux_dans_les_modules_26b():
    from evaluation.banc_elargi20 import JEUX20
    from evaluation.banc_elargi22 import JEUX22
    interdits = {"asteroid_capitalist", "asteroid capitalist", "blarglike", "cavebots", "off_line", "offline game"}
    for nom, jeu in {**JEUX20, **JEUX22}.items():
        interdits.update({nom, jeu["title"].lower()})
    assert len([m for m in interdits if "20" in m or "22" in m]) == 10
    for fichier in ("grille26.py", "repl26.py", "phase26b.py"):
        source = (RACINE/"agent"/fichier).read_text(encoding="utf-8").lower()
        trouves = sorted(m for m in interdits if m in source)
        assert not trouves, (fichier, trouves)
        assert not re.search(r"#[0-9a-f]{6}\b", source), fichier              # no colour of a game
        assert "todo" not in source and "fixme" not in source
        assert not re.search(r"(?:rgb|couleur|color)\s*==?\s*\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\)", source), fichier
    repl = (RACINE/"agent"/"repl26.py").read_text(encoding="utf-8")
    enfant = repl[repl.index("ENFANT26B = r'''"):repl.index("'''\n\n\nclass Bac26b")]
    assert repl.count("exec(") == 1 and "exec(" in enfant and "RLIMIT_AS" in enfant    # only in the capped process
    for fichier in ("grille26.py", "phase26b.py"):
        assert "exec(" not in (RACINE/"agent"/fichier).read_text(encoding="utf-8")


def test_phase_26a_intacte_et_bras_26a_final_identique_a_l_octet():
    from notebooks.generer_phase26 import code_bras26
    assert sha256(code_bras26("26a-final").encode()).hexdigest().startswith("4afdba9e68b476e1")
    proteges = ["agent/phase10.py", "agent/phase11.py", "agent/phase14b.py", "evaluation/score_public_phase13.py",
                "evaluation/phase14_banc.py", "agent/phase21.py", "agent/phase22.py", "agent/phase23.py",
                "agent/final23.py", "agent/phase24.py", "agent/final24.py", "agent/phase25.py", "agent/perception25.py",
                "agent/memoire25.py", "agent/phase26.py", "agent/vision26.py", "agent/controle26.py",
                "agent/hud_ocr26.py"]
    try:
        sortie = subprocess.run(["git", "diff", "--name-only", "0dfa378", "--", *proteges], cwd=RACINE, text=True,
                                capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        pytest.skip("git is not available")
    if sortie.returncode:
        pytest.skip("the reference revision is not in this checkout")
    assert sortie.stdout.strip() == ""


def test_bras_26b_assembles_et_distincts():
    from notebooks.generer_phase26b import BRAS26B, FINAL26B, code_bras26b
    grille, complet = code_bras26b("26b-grid"), code_bras26b("26b-full")
    assert grille != complet and code_bras26b("26b-final") == code_bras26b(FINAL26B) and set(BRAS26B) == {
        "26b-grid", "26b-full"}
    for source in (grille, complet):
        assert "class AgentPhase26B(AgentPhase26)" in source and "class Monde26b" in source
        assert "from agent." not in source                                    # one standalone file
        compile(source, "bras", "exec")


def test_carte_des_salles_libres_par_cotes_et_coordonnees():
    carte = Salles26b(accord=.85)
    a, b = np.arange(96) % 5+1, np.arange(96) % 7+1

    def entrer(signature, sortie):
        carte.voir(np.zeros(96, np.int32), 1., sortie)
        carte.voir(signature, 0.)
        return carte.voir(signature, 0.)

    assert entrer(a, None) == 0
    assert entrer(b, ("side", 0, 1)) == 1 and carte.coords[1] == (1, 0, 0)       # left by the right side
    assert entrer(a, ("side", 0, 1)) == 2 and carte.coords[2] == (2, 0, 0)       # looks like the first: another room
    assert entrer(b, ("side", 0, -1)) == 1                                      # back by the left side: known again
    assert entrer(a, ("side", 0, -1)) == 0 and len(carte.signatures) == 3
    assert carte.aretes[(0, ("side", 0, 1))] == [1, OUVERT26B] and carte.transitions == 4
    carte.verrouiller(0, ("side", -1, 0))
    assert carte.aretes[(0, ("side", -1, 0))] == [None, VERROU26B]


def test_agent_dit_au_modele_ou_il_est_sur_la_carte():
    env = MondeTuiles([["#####", "#@..#", "#####"]], tuile=24, marge=(16, 40))
    agent, _ = _agent26b(env)
    try:
        carte = agent.carte
        for signature, sortie in ((np.arange(96) % 5+1, None), (np.arange(96) % 7+1, ("side", 0, 1))):
            carte.voir(np.zeros(96, np.int32), 1., sortie)
            carte.voir(signature, 0.)
            agent.salle_libre = carte.voir(signature, 0.)
        carte.verrouiller(1, ("side", -1, 0))
        texte = agent._carte_texte()
        assert texte.startswith("ROOM 1,0 on the map (visit 1, 2 rooms seen)")
        assert "no way out: up" in texte and "sides never taken: left, right, down" in texte
        agent.salle_libre = 0
        assert "sides taken: right->1,0" in agent._carte_texte()
        assert any(l.startswith("ROOM 0,0") for l in agent._faits(5., {}))
        assert agent.bilan26()["carte26b"] == {"salles": 2, "transitions": 1, "aretes": {
            "0:right": [1, "OPEN"], "1:up": [None, "LOCKED_NEEDS_ITEM"]}}
    finally:
        agent.fermer(1.)


# ---- what the first cycle on the GPU taught ----

def test_pas_force_tant_qu_une_vie_reste_en_reserve():
    env = MondeTuiles([["###########", "#@...m...g#", "###########"]])
    env.patrouille = {(0, 1, 5): (0, 1)}
    monde = Monde26b()
    _, journal = piloter(env, monde, limite=40)
    assert monde.mobiles and monde.joueur is not None and monde.dangers()
    # the patroller that steps away just ahead of the player was not pushed: it had been seen moving alone
    assert not monde.pousses and not monde.caisses() and all(genre != "pousse" for _, genre in journal)
    monde.verrous.clear()                                    # (in this game a patroller refuses the step)
    forces = monde.compte["pas_forces"]
    monde.blessures, monde.impasses, monde.reserve = 1, 7, None
    monde._plan_exploration(TOUCHES)
    assert monde.compte["pas_forces"] == forces              # no life counter read and a step that cost: never
    monde.reserve, monde.impasses = 0, 7
    monde._plan_exploration(TOUCHES)
    assert monde.compte["pas_forces"] == forces              # the last life is not spent on a touch
    monde.reserve, monde.impasses, monde.forces[monde.salle()] = 1, 4, 9
    plan = monde._plan_exploration(TOUCHES)
    assert plan and len(plan) == 1 and monde.compte["pas_forces"] == forces+1    # a life to spare: go
    seul = monde.dangers
    monde.dangers = lambda: seul() | {(monde.joueur[0], monde.joueur[1]+2),      # two of them near: both may
                                      (monde.joueur[0], monde.joueur[1]-2)}
    monde.impasses = 4                                                           # touch on the same step
    monde._plan_exploration(TOUCHES)
    assert monde.compte["pas_forces"] == forces+1            # one life to spare is not enough for two touches
    monde.reserve, monde.impasses = 2, 4
    monde._plan_exploration(TOUCHES)
    assert monde.compte["pas_forces"] == forces+2


def test_un_look_qui_remplit_la_salle_n_est_ni_une_caisse_ni_un_danger():
    env = MondeTuiles([["#########", "#@......#", "#...g...#", "#########"]])
    monde = Monde26b()
    piloter(env, monde, limite=30)
    assert monde.joueur is not None
    sol = monde.lecture.centres[3, 2].copy()                 # what one misjudged step may have filed
    gemme = np.asarray((250., 250., 250.), np.float32)
    monde.mobiles, monde.mobiles_t, monde.pousses = [sol, gemme], [0., 0.], [sol.copy()]
    assert monde.dangers() == set() and monde.caisses() == set()
    assert len(monde.mobiles) == 1 and monde.mobiles[0] is gemme and monde.mobiles_t == [0.]
    assert monde.pousses == [] and monde.compte["looks_oublies"] == 2


def test_errance_reessaie_les_refus_puis_va_ou_l_on_a_le_moins_marche():
    env = MondeTuiles([["########", "#@.....#", "########"]])
    monde = Monde26b()
    piloter(env, monde, limite=30)
    assert monde.joueur is not None and not monde.proposer(TOUCHES)          # nothing left worth a step
    salle = monde.salle()
    monde.verrous[(salle, 1, 3, 0, 1)] = monde.version
    monde.errances = 0
    plan = monde.errer(TOUCHES)
    assert (salle, 1, 3, 0, 1) not in monde.verrous and plan                 # what refused is tried again
    r, c = monde.joueur
    moins = min(monde.passages[(salle, 1, k)] for k in range(1, 7) if k != c)
    sens = SENS26B[plan[0]]
    cible = max((k for k in range(1, 7) if k != c and monde.passages[(salle, 1, k)] == moins),
                key=lambda k: abs(k-c))
    assert sens == (0, 1 if cible > c else -1)                               # towards the least stepped on tile
    assert monde.compte["errances"] == 1


def test_repetition_sterile_refusee_et_exploration_par_le_code():
    env = MondeTuiles([["########", "#@.....#", "########"]], tuile=24, marge=(16, 40))
    agent, modele = _agent26b(env, reponse="tap ArrowUp")
    try:
        _jouer26b(agent, env, 60)
        assert agent.monde.joueur is not None and agent.statistiques["repetitions_refusees"] == 0
        pas = env.pas
        agent.chien.progres_t = -30.                         # nothing new for a long time
        agent.derniere_ligne, agent.repete = "tap ArrowUp -> ArrowUp is blocked here; NO EFFECT\n", 3
        ordre = Ordre26(brut=(Op21("appui", touches=("ArrowUp",)),), texte="tap ArrowUp")
        agent.palier, agent.palier_t = "P5", 0.
        t = agent.dernier_t
        assert agent._palier_modele(t, ordre) is None and "tap ArrowUp" in agent.bannies
        assert agent.statistiques["repetitions_refusees"] == 1 and agent.marche    # the walk is loaded for P3
        assert any(l.startswith("REFUSED, it did nothing: tap ArrowUp (send") for l in agent._faits(t, {}))
        autre = Ordre26(brut=(Op21("appui", touches=("ArrowRight",)),), texte="tap ArrowRight")
        assert agent._palier_modele(t+1.1, autre) is autre   # any other command plays
        _jouer26b(agent, env, 20, t0=round(t+.2, 2))
        assert env.pas > pas and agent.statistiques["explorations_grille"] >= 1
        agent.marche.clear()
        t2 = agent.dernier_t
        agent.palier, agent.palier_t = "P5", 0.
        agent.derniere_ligne, agent.repete = "tile walk -> screen changed\n", 0
        if t2-agent.bannies["tap ArrowUp"] < BAN26B:
            assert agent._palier_modele(t2, ordre) is None   # still refused within its six seconds
        agent.palier, agent.palier_t = "P5", 0.
        assert agent._palier_modele(agent.bannies["tap ArrowUp"]+BAN26B+.1, ordre) is ordre    # one new try
        assert "tap ArrowUp" not in agent.bannies
        agent.derniere_ligne = "tap ArrowUp -> ArrowUp is blocked here; NO EFFECT\n"
        agent.palier, agent.palier_t = "P5", 0.
        assert agent._palier_modele(t2+20., ordre) is None   # the same sterile line: refused at once
        agent.gain_t = t2+21.                                # the score moved: everything is allowed again
        agent.palier, agent.palier_t = "P5", 0.
        assert agent._palier_modele(t2+22., ordre) is ordre and not agent.bannies and not agent.steriles
    finally:
        agent.fermer(1.)


def test_exploration_hors_grille_va_vers_ce_qui_ne_bouge_pas_puis_change_de_touche():
    env = MondeTuiles([["#####", "#@..#", "#####"]], tuile=24, marge=(16, 40))
    agent, _ = _agent26b(env)
    try:
        agent.grille_refusee = True                          # not a tile world
        pistes = [SimpleNamespace(id=k, x=x, y=40., vitesse=v, espece=e, perdu=0)
                  for k, x, v, e in ((1, 20., 0., 0), (2, 60., 0., 1), (3, 30., 0., 2), (4, 90., 0., 1), (5, 25., 30., 1))]
        agent.causal.avatar = 1
        agent.vision.piste = lambda ident: next((p for p in pistes if p.id == ident), None)
        agent.vision.entites = lambda *a, **k: pistes
        agent.vision.especes = SimpleNamespace(danger=lambda e: e == 2, bonus=lambda e: False)
        premier = agent._explorer(5.)
        assert premier.mouvement == ("to", 2) and premier.texte == "TO E2"   # nearest still thing, not the danger
        agent.pilote.prendre(premier, 5.)
        assert agent._explorer(5.2) is None                  # its walk is flying: nothing else is sent
        agent.pilote.finir("reached")
        assert agent._explorer(6.).mouvement == ("to", 4)    # then the next one never tried
        assert agent._explorer(7.).mouvement == ("to", 2)    # all tried: the round starts again
        agent.causal.avatar = None                           # nobody to walk: the direction keys in turn
        a, b = agent._explorer(8.), agent._explorer(9.)
        assert a.brut[0].nom == "appui" and a.brut[0].touches != b.brut[0].touches
        assert agent.statistiques["explorations_entite"] == 3 and agent.statistiques["explorations_touche"] == 2
    finally:
        agent.fermer(1.)


def test_traversee_d_un_cote_ouvre_une_salle_sur_la_carte_meme_si_elle_ressemble():
    env = MondeTuiles([["#####", "#@..#", "#####"]], tuile=24, marge=(16, 40))
    agent, _ = _agent26b(env)
    try:
        agent.monde.look_joueur = None
        x0, y0, x1, y1 = agent.vision.mapper.roi_analyse()
        agent.vision.cellules[:] = False
        agent.vision.scene.rupture = False
        t = 10.

        def voir(fx, fy, ident=7):
            nonlocal t
            t = round(t+.2, 2)
            agent._cartographier(t, SimpleNamespace(id=ident, perdu=0, x=x0+fx*(x1-x0), y=y0+fy*(y1-y0)))

        for fx in (.5, .6, .8, .93):
            voir(fx, .5)
        assert agent.salle_libre == 0 and agent.carte.transitions == 0
        voir(.06, .5)                                        # out by the right side, in by the left one
        voir(.1, .5)
        voir(.14, .5)
        assert agent.statistiques["cotes_traverses"] == 1 and agent.salle_libre == 1
        assert agent.carte.coords[1] == (1, 0, 0) and agent.carte.aretes[(0, ("side", 0, 1))][0] == 1
        agent.vision.cellules[:1, :] = True                  # a few things move in the room: still the same room
        for fx in (.2, .3, .4):
            voir(fx, .5)
        assert agent.salle_libre == 1 and agent.carte.transitions == 1
        for fx in (.12, .05):
            voir(fx, .5)
        voir(.94, .5, ident=9)                               # lost by the left side, found again on the right
        voir(.9, .5, ident=9)
        voir(.86, .5, ident=9)
        assert agent.salle_libre == 0 and agent.carte.transitions == 2
        assert any(l.startswith("ROOM 0,0") and "right->1,0" in l for l in agent._faits(t, {}))
    finally:
        agent.fermer(1.)


def test_ce_qui_bouge_seul_deux_fois_n_est_plus_une_caisse():
    env = MondeTuiles([["#########", "#@......#", "#.......#", "#....m..#", "#########"]])
    env.patrouille = {(0, 3, 5): (0, 1)}
    monde = Monde26b()
    for _ in range(3):
        rgb = env.image()
        monde.regarder(rgb, gris(rgb), env.boite, 0.)
    monstre = monde.lecture.centres[4, 5].copy()            # (the lattice has the strip of HUD as its row 0)
    monde.pousses = [monstre]                                # one step had seemed to push it
    piloter(env, monde, limite=12)
    assert monde.joueur is not None and monde.compte["pousses_revoquees"] == 1
    assert not monde.pousses and len(monde.mobiles) == 1 and monde.dangers()


def _jouer_en_retard26b(agent, env, ticks, t0=.2):
    """The real timing: an action starts one decision after it was sent, and what it did shows in the last
    frame of that decision only."""
    actions, attente = [], None
    for k in range(ticks):
        t = round(t0+.2*k, 2)
        ancien = jpeg(env.image(), 95)
        if attente is not None:
            env.appuyer(attente)
        obs = _obs26b(t, env.image())
        obs.frames = [(round(t-.05*j, 2), ancien) for j in (3, 2, 1)]+[(t, obs.image)]
        action = agent.step(obs, [])
        actions.append(action)
        attente = action.params["key"] if action.tool == "press_key" else None
    return actions


def test_pas_juge_sur_sa_premiere_image_quand_le_jeu_repond_tout_de_suite():
    env = MondeTuiles([["#" * 31, "#@" + "." * 27 + "g#", "#" + "." * 29 + "#", "#" * 31]], tuile=24, marge=(16, 40))
    agent, _ = _agent26b(env)
    try:
        actions = _jouer_en_retard26b(agent, env, 110)
        stats = agent.statistiques
        assert env.points == 1 and stats["exceptions"] == 0, (env.points, dict(stats), dict(agent.monde.compte))
        assert stats["grille_vifs"] >= 10, dict(stats)
        marche = [k for k, a in enumerate(actions) if a.meta.get("phase26") == "route"]
        assert sum(1 for a, b in zip(marche, marche[1:]) if b == a+1) >= 10      # a step every decision
        juges = sum(v for k, v in stats.items() if k in ("grille_avance", "grille_bloque", "grille_inconnu"))
        assert juges+int(agent.attente_pas is not None) == stats["routes_pas"]                  # each one once
        assert stats["routes_pas"]-env.coups in (0, 1)       # (the last one sent had not started yet)
        assert stats["grille_bloque"] <= 3 and agent.monde.joueur is not None    # and none was misjudged
    finally:
        agent.fermer(1.)


def test_verdict_sur_une_image_refuse_quand_le_pas_n_y_est_pas_ou_qu_un_danger_est_proche():
    env = MondeTuiles([["#########", "#@......#", "#.......#", "#########"]])
    monde = Monde26b()
    piloter(env, monde, limite=8)
    assert monde.joueur is not None and monde.look_joueur is not None

    def lire():
        rgb = env.image()
        return monde.regarder(rgb, gris(rgb), env.boite, 9.)

    r, c = monde.joueur
    touche = next(k for k in TOUCHES if monde.passable((r+SENS26B[k][0], c+SENS26B[k][1])) is True)
    monde.attendre(touche)
    assert lire() and not monde.vu_avancer(touche)           # the key was not played yet: nothing to judge
    env.appuyer(touche)
    assert lire() and monde.vu_avancer(touche)               # the player sits one tile further: judged now
    sens = SENS26B[touche]
    monde.mobiles, monde.mobiles_t = [monde.lecture.centres[r+sens[0], c+sens[1]].copy()], [0.]
    monde.mobiles[0] = np.asarray(monde.lecture.centres[r, c], np.float32)+90.     # a look nothing shows
    assert monde.vu_avancer(touche)
    loin = np.abs(monde.lecture.centres-monde.lecture.centres[r, c]).max(axis=2) <= 2
    monde.dangers = lambda: {(r+sens[0], c+sens[1]+1)}       # something that moves alone two tiles away
    assert not monde.vu_avancer(touche) and loin.any()
