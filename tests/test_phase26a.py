"""Phase 26A: deterministic perception, HUD reading, control and the append-only prompt, lock by lock."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
import json
import math
import os
import re

import numpy as np
from PIL import Image, ImageDraw
import pytest

from harnais_local.chargeur import resoudre_donnees

resoudre_donnees()                                           # the official SDK types, wherever they are installed

from agent import vision26
from agent.controle26 import (AXES26, AVANCE_MAX26, EFFET26, PAS26, Balistique26, Causal26, Chronologie26, Grille26,
                              KeyState26, Ordre26, Pilote26, Rotation26, Sondes26, avance26, lire26, pas_action26)
from agent.hud_ocr26 import (Barres26, Compteur26, Hud26, LecteurChiffres26, Nouveaute26, hamming26, nombres26,
                             phash26, preparer26)
from agent.phase21 import Op21
from agent.phase26 import (JETONS_BRUT26, JETONS_MACRO26, PERIME_S26, AgentPhase26, Client26, Connexion26, image26,
                           prefixe26, taps26)
from agent.vision26 import (COLS26, PERDU26, ROWS26, SIM_DT26, TOP26, Blob26, CoordMapper26, Especes26, Fond26,
                            Gravite26, Piste26, Roi26, Suivi26, Vision26, bandes26, camera26, decoder26,
                            reduction26, segmenter26, surimprimer26, vue26)
from notebooks.generer_phase26 import BRAS26, MODULES26, code26, code_bras26

FOND = (14, 18, 30)
RACINE = Path(__file__).resolve().parents[1]


def cadre(l=400, h=250, fond=FOND):
    return np.full((h, l, 3), fond, np.uint8)


def carre(image, x, y, cote=10, couleur=(240, 200, 60)):
    image[int(y):int(y)+cote, int(x):int(x)+cote] = couleur
    return image


def jpeg(image, qualite=80):
    tampon = BytesIO()
    Image.fromarray(image).save(tampon, "JPEG", quality=qualite)
    return tampon.getvalue()


# ---- CoordMapper and the game area ----

@pytest.mark.parametrize("taille,roi", [((1600, 1000), None), ((1600, 1000), (200, 120, 1400, 880)),
                                        ((801, 599), (3, 7, 640, 511)), ((480, 320), None)])
def test_coordmapper_aller_retour_au_pixel(taille, roi):
    mapper = CoordMapper26(*taille, reduction26(*taille))
    if roi:
        mapper.rogner(roi)
    x0, y0, x1, y1 = mapper.roi
    for x, y in ((x0, y0), (x1-1, y1-1), ((x0+x1)//2, (y0+y1)//2), (x0+17, y1-23)):
        gx, gy = mapper.natif_vers_grille(x, y)
        assert 0 <= gx <= 999 and 0 <= gy <= 999
        bx, by = mapper.grille_vers_natif(gx, gy)
        assert abs(bx-x) <= 1 and abs(by-y) <= 1
        nx, ny = mapper.norme_vers_natif(*mapper.natif_vers_norme(x, y))
        assert abs(nx-x) <= 1e-6 and abs(ny-y) <= 1e-6
        rx, ry = mapper.rogne_vers_natif(*mapper.natif_vers_rogne(x, y))
        assert (rx, ry) == (x, y)
        ax, ay = mapper.natif_vers_analyse(x, y)
        mx, my = mapper.analyse_vers_natif(ax, ay)
        assert abs(mx-x) <= 1e-6 and abs(my-y) <= 1e-6
    assert mapper.natif_vers_grille(x0, y0) == (0, 0) and mapper.natif_vers_grille(x1-1, y1-1) == (999, 999)


def test_roi_ne_coupe_que_les_bandes_uniformes_et_jamais_un_hud():
    image = cadre()
    image[60:200, 80:320] = (40, 70, 40)                    # the game
    boite = bandes26(image)
    assert boite == (80, 60, 320, 200)
    hud = image.copy()
    hud[10:18, 20:60:2] = (255, 255, 255)                   # a line of glyphs in the top band
    x0, y0, x1, y1 = bandes26(hud)
    assert y0 <= 10 and x0 <= 20                            # the band with the HUD is kept
    assert bandes26(cadre()) is None                        # a blank frame says nothing


def test_roi_s_etend_du_menu_au_jeu_sans_retrecir():
    mapper = CoordMapper26(1600, 1000, 4)
    roi = Roi26(mapper)
    titre = cadre()
    titre[80:170, 120:280] = (60, 60, 120)                  # a small title card
    roi.evaluer(titre)
    petit = mapper.roi
    assert petit != (0, 0, 1600, 1000)
    jeu = cadre()
    jeu[20:240, 20:380] = (40, 70, 40)                      # the game is larger than its title
    roi.evaluer(jeu)
    grand = mapper.roi
    assert grand[0] <= petit[0] and grand[1] <= petit[1] and grand[2] >= petit[2] and grand[3] >= petit[3]
    assert (grand[2]-grand[0])*(grand[3]-grand[1]) > (petit[2]-petit[0])*(petit[3]-petit[1])
    roi.evaluer(titre)                                      # the title again: the area does not shrink back
    assert mapper.roi == grand


# ---- the hot lane ----

def _scene(rng, particules=0, image_n=0):
    """One frame of a steady scene: fourteen objects on their way, a HUD, and noise particles if asked."""
    image = Image.new("RGB", (1600, 1000), FOND)
    dessin = ImageDraw.Draw(image)
    for k in range(14):
        x = (60+107*k+(6+k % 5)*image_n) % 1500
        y = (90+61*k+(3+k % 4)*image_n) % 880
        dessin.ellipse((x, y, x+48, y+48), fill=(200, 110, 60))
    for _ in range(particules):
        x, y = int(rng.integers(0, 1590)), int(rng.integers(0, 990))
        dessin.rectangle((x, y, x+5, y+5), fill=tuple(int(v) for v in rng.integers(90, 255, 3)))
    dessin.text((24, 20), "SCORE 120", fill=(255, 255, 255))
    return jpeg(np.asarray(image))


@pytest.mark.skipif(vision26.cv2 is None, reason="the budget is stated for the OpenCV path")
@pytest.mark.parametrize("particules", [0, 300])
def test_voie_chaude_sous_3_5_ms_sur_1600x1000(particules):
    rng = np.random.default_rng(7)
    images = [_scene(rng, particules, i) for i in range(40)]
    medianes = []
    for _ in range(8):                                       # the best of eight runs: the budget, not the machine's load
        vision = Vision26(1600, 1000)
        temps = []
        for i, image in enumerate(images):
            debut = perf_counter()
            vision.voir(image, i*SIM_DT26)
            temps.append((perf_counter()-debut)*1000)
        medianes.append(median(temps[4:]))
        assert len(vision.suivi.pistes) <= 2*TOP26
    assert min(medianes) <= 3.5, medianes


def test_plafond_top_24_avec_300_particules():
    rng = np.random.default_rng(3)
    rgb = decoder26(_scene(rng, 300), 4)
    blobs, encre = segmenter26(rgb, (0, 0, 400, 250), 4, Fond26())
    assert 0 < len(blobs) <= TOP26 and encre < .6
    assert blobs[0].aire >= blobs[-1].aire


def test_decodage_reduit_et_repli_sans_opencv(monkeypatch):
    image = np.zeros((1000, 1600, 3), np.uint8)
    image[:, :800] = (200, 40, 40)
    data = jpeg(image)
    a = decoder26(data, 4)
    assert a.shape == (250, 400, 3) and a[100, 100, 0] > 150 and a[100, 300, 0] < 60
    monkeypatch.setattr(vision26, "cv2", None)
    b = decoder26(data, 4)
    assert b.shape == (250, 400, 3) and b[100, 100, 0] > 150
    vision = Vision26(1600, 1000)
    for i in range(3):
        scene = vision.voir(carre(cadre(), 100+8*i, 100), i*SIM_DT26)
    assert scene.connue and scene.playfield_cells >= 1 and any(p.age >= 3 for p in vision.suivi.pistes)


# ---- camera ----

def _texture(rng, l=400, h=250):
    return np.repeat(np.repeat(rng.integers(20, 230, (h//5, l//5), dtype=np.uint8), 5, axis=0), 5, axis=1)


def test_camera_ignore_un_hud_fixe_et_refuse_un_fond_uni():
    rng = np.random.default_rng(42)
    monde = _texture(rng, 460, 250)
    avant, apres = monde[:, 20:420].copy(), monde[:, 14:414].copy()      # the world moves 6 px to the right
    for image in (avant, apres):
        image[:28] = 0                                                   # a fixed HUD band on top
        image[8:16, 20:90] = 255
    assert camera26(avant, apres, (0, 0, 400, 250), 4) is not None
    dx, dy = camera26(avant, apres, (0, 0, 400, 250), 4)
    assert abs(dx-6) <= .75 and abs(dy) <= .75
    uni = np.full((250, 400), 40, np.uint8)
    assert camera26(uni, uni.copy(), (0, 0, 400, 250), 4) is None
    assert camera26(avant, avant.copy(), (0, 0, 400, 250), 4) is None    # nothing moved
    loin = np.roll(avant, 30, axis=1)                                    # 120 native px in one frame: impossible
    assert camera26(avant, loin, (0, 0, 400, 250), 4) is None


def test_objets_qui_derivent_ensemble_ne_sont_pas_une_camera():
    avant, apres = np.full((250, 400), 20, np.uint8), np.full((250, 400), 20, np.uint8)
    for x, y in ((60, 60), (150, 120), (260, 80), (330, 180), (100, 200)):
        avant[y:y+16, x:x+16] = 200
        apres[y+4:y+20, x:x+16] = 200                        # five rocks fall together
    for image in (avant, apres):
        image[100:112, 300:312] = 240                        # the player and two pickups do not move
        image[40:48, 200:208] = 150
        image[210:218, 40:48] = 150
    assert camera26(avant, apres, (0, 0, 400, 250), 4) is None


# ---- identity ----

def test_suivi_cinq_passes():
    suivi = Suivi26()
    a = Blob26(100., 100., 10., 10., 100., (240., 200., 60.), 1.)
    b = Blob26(300., 60., 12., 12., 144., (60., 200., 240.), 1.)
    suivi.suivre([a, b], 0., SIM_DT26)
    ida, idb = (p.id for p in suivi.pistes)
    # pass 1: same colour, shape and place
    suivi.suivre([Blob26(101., 100., 10., 10., 100., (240., 200., 60.), 1.), b], .05, SIM_DT26)
    assert suivi.pistes[0].id == ida and suivi.pistes[0].passe == 1
    # pass 2: the same object moved further than a step
    suivi.suivre([Blob26(119., 100., 10., 10., 100., (240., 200., 60.), 1.), b], .10, SIM_DT26)
    assert suivi.pistes[0].id == ida and suivi.pistes[0].passe == 2
    # pass 3: same place, another colour (a hit flash)
    x = suivi.pistes[0].prevoir(SIM_DT26)[0]
    suivi.suivre([Blob26(x, 100., 10., 10., 100., (255., 255., 255.), 1.), b], .15, SIM_DT26)
    assert suivi.pistes[0].id == ida and suivi.pistes[0].passe == 3
    assert suivi.pistes[0].rgb[2] < 100                      # a flash does not repaint the track
    # pass 4: same place, another size (overlapping boxes)
    x = suivi.pistes[0].prevoir(SIM_DT26)[0]
    suivi.suivre([Blob26(x, 100., 16., 16., 256., (10., 250., 10.), 1.), b], .20, SIM_DT26)
    assert suivi.pistes[0].id == ida and suivi.pistes[0].passe == 4
    # pass 5: something new gets a new identity
    x = suivi.pistes[0].prevoir(SIM_DT26)[0]
    suivi.suivre([Blob26(x, 100., 16., 16., 256., (10., 250., 10.), 1.), b,
                  Blob26(30., 220., 8., 8., 64., (200., 30., 200.), 1.)], .25, SIM_DT26)
    assert len(suivi.pistes) == 3 and suivi.pistes[2].id not in (ida, idb) and suivi.pistes[1].id == idb


def test_track_coasting_six_images_sans_perdre_l_identite_et_kalman_sim_dt():
    suivi = Suivi26()
    for i in range(8):                                       # 2 px per frame = 40 px/s at sim_dt 0.05
        suivi.suivre([Blob26(100.+2*i, 100., 10., 10., 100., (240., 200., 60.), 1.)], i*SIM_DT26, SIM_DT26)
    piste = suivi.pistes[0]
    ident = piste.id
    assert abs(piste.vx-40.) <= 4. and abs(piste.vy) <= 1.
    for i in range(8, 8+PERDU26):                            # six frames without the object (a blink)
        suivi.suivre([], i*SIM_DT26, SIM_DT26)
    assert suivi.pistes and suivi.pistes[0].id == ident and suivi.pistes[0].perdu == PERDU26
    assert abs(suivi.pistes[0].x-(114.+2*PERDU26)) <= 3.     # it coasted on its filter
    suivi.suivre([Blob26(100.+2*14, 100., 10., 10., 100., (240., 200., 60.), 1.)], 14*SIM_DT26, SIM_DT26)
    assert suivi.pistes[0].id == ident and suivi.pistes[0].perdu == 0
    for i in range(15, 15+PERDU26+1):
        suivi.suivre([], i*SIM_DT26, SIM_DT26)
    assert not suivi.pistes                                  # a seventh frame of absence drops it


def test_pas_de_temps_borne_et_purge_des_vitesses():
    vision = Vision26(1600, 1000)
    for i in range(6):
        vision.voir(carre(cadre(), 100+8*i, 100), i*SIM_DT26)
    piste = max(vision.suivi.pistes, key=lambda p: p.age)
    assert piste.vitesse > 80.
    vision.voir(carre(cadre(), 100+8*6, 100), 5*SIM_DT26+.6)  # a gap longer than 0.35 s: velocities are void
    assert all(p.vitesse < 80. for p in vision.suivi.pistes)
    vision.purger(vitesses=True)
    assert all(p.vx == 0 and p.vy == 0 for p in vision.suivi.pistes)
    vision.purger()
    assert not vision.suivi.pistes and vision.avatar is None


def test_deux_objets_de_couleurs_differentes_qui_se_touchent_restent_deux():
    image = cadre()
    image[100:124, 100:124] = (40, 230, 130)                 # a pad
    image[108:120, 122:134] = (250, 215, 70)                 # the player touching it
    blobs, _ = segmenter26(image, (0, 0, 400, 250), 4, Fond26())
    assert len(blobs) == 2
    assert {vision26.nom_couleur26(b.rgb) for b in blobs} == {"green", "yellow"}
    bouton = cadre()
    bouton[100:130, 100:200] = (70, 70, 160)
    bouton[110:120, 120:180:3] = (250, 250, 250)             # a label inside a button: one object
    blobs, _ = segmenter26(bouton, (0, 0, 400, 250), 4, Fond26())
    assert len(blobs) == 1


def test_especes_danger_sur_preuve_et_retrogradation_sur_gain():
    especes = Especes26()
    rouge = Piste26(1, 0., 0., 10., 10., 100., (230., 40., 40.), .78, 0.)
    vert = Piste26(2, 0., 0., 8., 8., 64., (40., 230., 90.), .78, 0.)
    r, v = especes.classer(rouge), especes.classer(vert)
    assert r != v and especes.classer(Piste26(3, 5., 5., 11., 10., 105., (228., 44., 38.), .8, 0.)) == r
    assert not especes.danger(r)
    especes.mort(r, contact=False)
    assert not especes.danger(r)                             # one death without contact proves nothing
    especes.mort(r, contact=False)
    assert especes.danger(r)                                 # two correlated deaths do
    especes.mort(v, contact=True)
    assert especes.danger(v)                                 # one death on an approaching contact does
    especes.gain(v)
    assert not especes.danger(v) and especes.bonus(v)        # it pays: never a danger


def test_contact_bord_a_bord_et_attribution():
    vision = Vision26(1600, 1000)
    for i in range(5):
        image = carre(cadre(), 100, 100, 10, (90, 200, 250))
        carre(image, 130-5*i, 100, 10, (230, 40, 40))        # a red thing closes on the player
        carre(image, 300, 200, 10, (40, 230, 90))            # a green thing far away
        vision.voir(image, i*SIM_DT26)
    joueur = min(vision.suivi.pistes, key=lambda p: abs(p.x-105)+abs(p.y-105))
    vision.avatar = joueur.id
    proches = vision.voisins()
    assert len(proches) == 1 and proches[0][1] < 12. and proches[0][2] > 0
    assert vision.signaler_mort() == 1
    assert vision.especes.danger(proches[0][0].espece)
    lointain = next(p for p in vision.suivi.pistes if p.x > 250)
    assert not vision.especes.danger(lointain.espece)


def test_mort_attribuee_a_ce_qui_a_touche_et_poursuivi_sa_route_pas_a_ce_qui_a_ete_ramasse():
    vision = Vision26(1600, 1000)
    for i in range(30):
        image = carre(cadre(), 100, 100, 10, (90, 200, 250))            # the player stands still
        if i < 14:
            carre(image, 150-4*i, 100, 10, (230, 40, 40))               # a red thing crosses it and goes on
        else:
            carre(image, 150-4*i, 100, 10, (230, 40, 40))
        if i < 10:
            carre(image, 100, 113, 8, (40, 230, 90))                    # a green thing right under it, then gone
        vision.voir(image, i*SIM_DT26)
        if i == 3:
            vision.avatar = min(vision.suivi.pistes, key=lambda p: abs(p.x-105)+abs(p.y-105)).id
    especes = {vision26.nom_couleur26(p.rgb): p.espece for p in vision.suivi.pistes}
    rouge = especes["red"]
    vert = next(e for _, _, e, _ in vision.contacts if e != rouge)
    assert vision.signaler_mort() >= 1                                  # the counter drops a second later
    assert vision.especes.danger(rouge) and not vision.especes.danger(vert)


def test_playbook_sans_la_lecture_perimee_du_hud_des_qu_il_est_mesure():
    agent, _ = _agent()
    agent.playbook = "PLAN: collect two pickups.\nHUD: score=0 lives=3\nSCORING: pickups pay."
    assert "HUD: score=0" in agent._entete(1.)
    agent.hud_lu = True
    entete = agent._entete(1.)
    assert "HUD: score=0" not in entete and "PLAN: collect two pickups." in entete and "SCORING" in entete


def test_gravite_seulement_sur_trois_chutes_stables():
    gravite = Gravite26()
    for chute in range(3):
        vy = 0.
        gravite.voir(0., SIM_DT26)
        for _ in range(6):
            vy += 30.
            gravite.voir(vy, SIM_DT26)
        assert (gravite.g is None) == (chute < 2) or chute == 2
        gravite.voir(0., SIM_DT26)
    assert gravite.g == pytest.approx(600., rel=.05)
    bruit = Gravite26()
    for ay in (200., 900., 400.):
        vy = 0.
        bruit.voir(0., SIM_DT26)
        for _ in range(5):
            vy += ay*SIM_DT26
            bruit.voir(vy, SIM_DT26)
        bruit.voir(0., SIM_DT26)
    assert bruit.g is None                                   # unequal accelerations: not a gravity
    pousse = Gravite26()
    for _ in range(4):
        vy = 0.
        pousse.voir(0., SIM_DT26, appuye_vertical=True)
        for _ in range(6):
            vy += 30.
            pousse.voir(vy, SIM_DT26, appuye_vertical=True)
    assert pousse.g is None                                  # the player pushed down: not a fall


# ---- the causal matrix ----

def _monde(mapping, *, frames=120, vitesse=3., gravite=0., camera=False, objets=1, suite=None):
    """Synthetic tracks: a player moved by `mapping` (key -> direction) and objects of their own."""
    rng = np.random.default_rng(5)
    chrono = Chronologie26()
    causal = Causal26(4, chrono)
    suivi = Suivi26()
    suite = suite or ["ArrowRight", "", "ArrowLeft", "ArrowUp", "", "ArrowDown", "ArrowLeft", "ArrowRight", "",
                      "ArrowUp", "ArrowDown", "ArrowRight"]
    x, y, vy = 200., 125., 0.
    autres = [[60.+40*k, 40.+30*k, 2.+k, 1.5] for k in range(objets)]
    for f in range(frames):
        touche = suite[(f//6) % len(suite)]
        chrono.etats[f] = frozenset({touche}) if touche else frozenset()
    for f in range(frames):
        blobs = [Blob26(x, y, 10., 10., 100., (240., 200., 60.), 1.)]
        blobs += [Blob26(o[0], o[1], 14., 14., 196., (200., 90., 50.), .78) for o in autres]
        suivi.suivre(blobs, f*SIM_DT26, SIM_DT26)
        if f:
            causal.observer(suivi.pistes, f-1, f, (1.5, 0.) if camera else None)
            causal.juger(suivi.pistes, f*SIM_DT26)
        for touche in chrono.etats[f]:
            dx, dy = mapping.get(touche, (0, 0))
            x, y = x+dx*vitesse, y+dy*vitesse
        if gravite:
            vy += gravite
            y += vy
            if y > 200.:
                y, vy = 120., 0.
        if camera:
            x += 1.5
        for o in autres:
            o[0], o[1] = o[0]+o[2], o[1]+o[3]
            if not 20 < o[0] < 380:
                o[2] = -o[2]
            if not 20 < o[1] < 230:
                o[3] = -o[3]
        x, y = min(390., max(10., x)), min(240., max(10., y))
    return causal, suivi


def _sosie(causal, suivi, vitesse):
    """The player's track ends; a track that looks like it stands near, moving `vitesse` per frame while
    ArrowRight is held for two seconds."""
    vrai = next(p for p in suivi.pistes if p.id == causal.avatar)
    sosie = SimpleNamespace(id=900, perdu=False, texte=False, decor=False, mx=vrai.x+12., my=vrai.y, x=vrai.x+12.,
                            y=vrai.y, rgb=vrai.rgb, aire=vrai.aire, age=99, course=0., l=10., h=10.)
    for k in range(41):
        causal.chrono.etats[120+k] = frozenset({"ArrowRight"})
    for k in range(1, 41):
        sosie.mx = sosie.x = sosie.x+vitesse
        causal.observer([sosie], 119+k, 120+k, None)
        causal.juger([sosie], (120+k)*SIM_DT26)
        if k == 3:
            assert causal.avatar == 900                      # named by its look, near where the player was
    return causal


def test_sosie_que_les_touches_ne_bougent_pas_est_refuse():
    causal, suivi = _monde(AXES26, objets=1)
    assert causal.avatar is not None and math.hypot(*causal.W["ArrowRight"]) >= 2.
    causal = _sosie(causal, suivi, 0.)                       # ArrowRight moves the player; this one stays put
    assert causal.avatar is None and 900 in causal.refuses
    sosie = SimpleNamespace(id=900, perdu=False, texte=False, decor=False, mx=0., my=0., x=0., y=0.,
                            rgb=causal.apparence[0], aire=causal.apparence[1], age=99, course=0., l=10., h=10.)
    assert causal.juger([sosie], 161*SIM_DT26+4.) is None    # set aside for five seconds, not for ever:
    assert causal.juger([sosie], 161*SIM_DT26+6.) == 900     # a player a wall held is found again


def test_joueur_retrouve_par_son_allure_est_confirme_par_ses_touches():
    causal, suivi = _monde(AXES26, objets=1)
    causal = _sosie(causal, suivi, 3.)                       # it goes right as ArrowRight says: the player
    assert causal.avatar == 900 and not causal.douteux and not causal.refuses


def test_w_nomme_le_joueur_et_pas_un_objet_qui_derive():
    causal, suivi = _monde(AXES26, objets=3)
    joueur = min(suivi.pistes, key=lambda p: p.aire)
    assert causal.avatar == joueur.id
    for touche in ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"):
        dx, dy = causal.W[touche]
        assert math.hypot(dx-3*AXES26[touche][0], dy-3*AXES26[touche][1]) < .6
    assert causal.anormales() == {} and causal.texte() == ""


def test_aucun_faux_inverted_sur_camera_gravite_ou_derive():
    for options in ({"camera": True}, {"gravite": .8}, {"objets": 4}):
        causal, _ = _monde(AXES26, **options)
        assert causal.texte() == "", options
        assert all(sens == AXES26[k] for k, sens in causal.preuves.items()), options
    seuls = Causal26(4, Chronologie26())                     # no input at all: nothing is ever asserted
    suivi = Suivi26()
    for f in range(60):
        suivi.suivre([Blob26(50.+3*f, 60., 12., 12., 144., (200., 90., 50.), .78)], f*SIM_DT26, SIM_DT26)
        if f:
            seuls.observer(suivi.pistes, f-1, f, None)
            assert seuls.juger(suivi.pistes, f*SIM_DT26) is None
    assert not seuls.W and not seuls.preuves


def test_vaisseau_rotatif_jamais_classe_inverse():
    rotation = Rotation26()
    cap, vitesse = 0., 20.
    for f in range(60):
        usage = {}
        if f % 12 < 6:
            usage["ArrowLeft"] = 1
            cap -= .12
        elif f % 12 < 9:
            usage["ArrowRight"] = 1
            cap += .12
        if f % 8 < 3:
            usage["ArrowUp"] = 1
            vitesse += 6.
        else:
            vitesse = max(8., vitesse-1.)
        rotation.observer(vitesse*math.cos(cap), vitesse*math.sin(cap), usage)
    assert rotation.prouvee
    causal, _ = _monde({"ArrowLeft": (1, 0), "ArrowRight": (-1, 0), "ArrowUp": (0, 1), "ArrowDown": (0, -1)})
    assert causal.texte()                                    # the same inputs on a plain inverted player: proven
    tourne = Causal26(4, Chronologie26())
    tourne.rotation = True
    tourne._prouver(causal.jugement)
    assert tourne.preuves == {} and tourne.texte() == ""     # a ship known to turn asserts nothing
    droit = Rotation26()
    for f in range(60):
        droit.observer(60. if f % 12 < 6 else -60., 0., {"ArrowRight": 1} if f % 12 < 6 else {"ArrowLeft": 1})
    assert not droit.prouvee                                 # a plain left/right player is not a turning ship


def test_inversion_prouvee_puis_traduite_avec_la_touche_logique_dans_le_journal():
    inverse = {"ArrowLeft": (1, 0), "ArrowRight": (-1, 0), "ArrowUp": (0, 1), "ArrowDown": (0, -1)}
    causal, suivi = _monde(inverse)
    assert causal.avatar is not None
    assert set(causal.anormales()) == {"ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"}
    assert "ArrowLeft->RIGHT [INVERTED]" in causal.texte()
    assert causal.physique("ArrowRight") == "ArrowLeft" and causal.physique("ArrowUp") == "ArrowDown"
    assert causal.physique("Space") == "Space"
    permute = {"ArrowLeft": (-1, 0), "ArrowUp": (1, 0), "ArrowRight": (0, 1), "ArrowDown": (0, -1)}
    causal2, _ = _monde(permute)
    assert "ArrowUp->RIGHT [REMAPPED]" in causal2.texte() and "ArrowLeft" not in causal2.anormales()
    assert causal2.physique("ArrowRight") == "ArrowUp" and causal2.physique("ArrowDown") == "ArrowRight"
    agent, _ = _agent()
    agent.causal.preuves = dict(causal.preuves)
    action = agent._envoyer_brut([Op21("tenir", touches=("ArrowRight",), ms=300)], None, 1., "actor")
    assert action.params["steps"][0]["keys"] == ["ArrowLeft"]            # the key that really goes right
    assert action.meta["commande26"] == "hold ArrowRight 300"            # the model's own word in the log
    agent._clore(2.)
    assert agent.journal[-1].startswith("hold ArrowRight 300 ->")        # never the translated key: no double flip


def test_retard_moteur_kalman_sur_cinq_mesures():
    causal = Causal26(4, Chronologie26())
    assert causal.delai == 1
    for _ in range(5):
        causal.retard_mesure(2)
    assert causal.delai == 2
    for _ in range(10):
        causal.retard_mesure(0)                              # only the first five actions calibrate
    assert causal.delai == 2 and causal.retard_n == 5


def test_chronologie_des_touches_par_image():
    chrono = Chronologie26()
    action = SimpleNamespace(tool="sequence", params={"steps": [
        {"keys": ["ArrowRight"], "buttons": [], "duration_frames": 3},
        {"keys": ["ArrowRight", "ArrowUp"], "buttons": [], "duration_frames": 2}]})
    chrono.envoyer(action)
    chrono.confirmer({"ok": True, "frame": 40}, 36)
    assert chrono.usage(36, 40) == {} and chrono.usage(40, 45) == {"ArrowRight": 5, "ArrowUp": 2}
    assert chrono.usage(45, 49) == {"ArrowRight": 4, "ArrowUp": 4}       # the last state stays held
    assert chrono.usage(41, 46, 1) == chrono.usage(40, 45)               # shifted by the motor delay
    chrono.envoyer(SimpleNamespace(tool="skip", params={}))
    chrono.confirmer({"ok": True, "frame": 44}, 40)
    assert chrono.usage(45, 49) == {"ArrowRight": 4, "ArrowUp": 4}       # skip changes nothing
    chrono.envoyer(SimpleNamespace(tool="press_key", params={"key": "ArrowLeft"}))
    chrono.confirmer({"ok": False}, 44)
    assert chrono.usage(48, 52) == {"ArrowRight": 4, "ArrowUp": 4}       # a refused reply was not played
    assert pas_action26(SimpleNamespace(tool="scroll", params={})) is None


# ---- HUD ----

def test_nombres_suffixes_devises_fractions_et_horloges():
    assert nombres26("Score 1.2K") == [("score", 1200., None)]
    assert nombres26("Cash $1,500") == [("cash", 1500., None)]
    assert nombres26("Gold 3.5M  Gems 12") == [("gold", 3500000., None), ("gems", 12., None)]
    assert nombres26("Wood 0/3") == [("wood", 0., 3.)]
    assert nombres26("Time 02:15") == [] and nombres26("1:02:03 left") == []
    assert nombres26("Scoreo") == [("score", 0., None)]       # a zero read as a letter, glued to its word
    assert nombres26("Score4Level1") == [("score", 4., None), ("level", 1., None)]
    assert nombres26("Lives 1O") == [("lives", 10., None)]
    assert nombres26("no number here") == []


def test_mediane_sur_trois_lectures_et_compteur_qui_tourne_seul():
    compteur = Compteur26("score", 0.)
    assert compteur.lire(10., None, 0., True) is None
    assert compteur.lire(10., None, .5, True) is None and compteur.valeur == 10.
    assert compteur.lire(70., None, 1., True) is None        # one wild read: the median holds
    assert compteur.valeur == 10.
    assert compteur.lire(20., None, 1.5, True) == (10., 20.)
    assert compteur.lire(20., None, 2., True) is None
    horloge = Compteur26("energy", 0.)
    changements = []
    for i, valeur in enumerate([5., 5., 6., 6., 7., 7., 8., 8., 9., 9., 10., 10.]):
        changements.append(horloge.lire(valeur, None, i*.5, False))
    assert horloge.horloge                                   # +1 every second with no input: a clock
    actif = Compteur26("score", 0.)
    for i, valeur in enumerate([5., 5., 6., 6., 7., 7., 8., 8., 9., 9.]):
        actif.lire(valeur, None, i*.5, True)
    assert not actif.horloge                                 # the same pace under inputs: still evidence


def test_evenements_hud_et_exclusions():
    mapper = CoordMapper26(1600, 1000, 4)
    hud = Hud26(mapper, lecteur=SimpleNamespace(nom="test", lire=lambda coupes: []))

    def passe(t, textes, actif=True):
        from concurrent.futures import Future
        futur = Future()
        futur.set_result((hud.uid, t, actif, [((20+400*i, 10, 300+400*i, 40), texte, .9)
                                             for i, texte in enumerate(textes)], 3., len(textes)))
        hud.future = futur
        return hud.recevoir()

    assert passe(0., ["Score 0", "Lives 3", "Time 00:10"]) == []
    assert passe(.5, ["Score 0", "Lives 3", "Time 00:11"]) == []
    assert passe(1., ["Score 10", "Lives 3", "Time 00:12"]) == []        # one read is not yet a fact
    assert passe(1.5, ["Score 10", "Lives 3", "Time 00:13"]) == [("+SCORE", "score", 0., 10.)]
    assert passe(2., ["Score 10", "Lives 2", "Time 00:14"]) == []
    assert passe(2.5, ["Score 10", "Lives 2", "Time 00:15"]) == [("-LIFE", "lives", 3., 2.)]
    assert "time" not in hud.compteurs and hud.texte() == "score 10 | lives 2"
    assert hud.score() == 10. and hud.inventaire() == (("lives", 2.), ("score", 10.))
    assert {"score", "lives", "time"} <= hud.mots
    hud.reinitialiser()
    assert hud.texte() == "" and passe(3., ["Score 99"]) == []           # another game: nothing carries over


def test_resultat_ocr_d_un_autre_episode_est_rejete():
    from concurrent.futures import Future
    hud = Hud26(CoordMapper26(1600, 1000, 4), lecteur=SimpleNamespace(nom="test", lire=lambda c: []))
    futur = Future()
    futur.set_result((hud.uid, 1., True, [((0, 0, 100, 30), "Score 5", .9)], 2., 1))
    hud.future = futur
    hud.reinitialiser()                                      # the game changed while the read was running
    hud.future = futur
    assert hud.recevoir() == [] and hud.compteurs == {}


def test_proxy_barres_et_coeurs_baisse_de_20_pour_cent():
    barres = Barres26()
    boite = (0, 0, 400, 250)

    def coeurs(n, mobile=False):
        pistes = [Piste26(i+1, 20.+14*i, 12., 10., 10., 80., (230., 40., 60.), .8, 0., immobile=30, espece=1)
                  for i in range(n)]
        if mobile:                                           # a red object of the game crossing the band
            pistes.append(Piste26(9, 200., 15., 30., 30., 700., (230., 40., 40.), .8, 0., immobile=0))
        return pistes

    for _ in range(4):
        assert barres.voir(coeurs(5), boite) == []
    assert barres.voir(coeurs(5, mobile=True), boite) == []  # what moves is not a bar
    assert barres.voir(coeurs(4), boite) == []               # first read of the drop: not yet
    assert barres.voir(coeurs(4), boite) == ["top"]          # confirmed: -20 %
    assert barres.voir(coeurs(4), boite) == []               # reported once
    for _ in range(4):
        barres.voir(coeurs(4), boite)
    assert barres.voir(coeurs(5), boite) == []               # a gain is not a hit


def test_phash_invariant_au_chrono_du_hud():
    rng = np.random.default_rng(11)
    salle = _texture(rng)
    autre = _texture(rng)
    boite = (0, 0, 400, 250)
    a = salle.copy()
    b = salle.copy()
    a[6:16, 20:80] = 255                                     # the HUD clock shows another time
    b[6:16, 20:110] = 255
    b[234:246, 300:390] = 180
    assert hamming26(phash26(a, boite), phash26(b, boite)) == 0
    assert hamming26(phash26(a, boite), phash26(autre, boite)) > 12
    nouveaute = Nouveaute26()
    assert nouveaute.voir(a, boite) and not nouveaute.voir(b, boite) and nouveaute.voir(autre, boite)
    assert not nouveaute.voir(a, boite)                      # a room seen before is not news


def test_ocr_lit_frame_raw_agrandi_deux_fois_en_sombre_sur_clair():
    natif = np.full((100, 300, 3), 20, np.uint8)
    natif[40:60, 50:150:6] = 240                             # light strokes on a dark ground
    coupe = preparer26(natif, (50, 40, 150, 60))
    assert coupe.shape[0] == 2*(20+2*5) and coupe.shape[1] == 2*(100+2*5)
    assert coupe[coupe.shape[0]//2, 2*5].max() < 60 and coupe[2, 2].min() > 200     # dark strokes, light ground
    assert (coupe[::2, ::2] == coupe[1::2, 1::2]).all()                           # nearest neighbour, twice
    assert preparer26(natif, (10, 10, 12, 12)) is not None and preparer26(natif, (400, 400, 420, 420)) is None


def test_repli_chiffres_sans_paquet_ocr():
    lecteur = LecteurChiffres26()
    image = Image.new("RGB", (220, 44), (250, 250, 250))
    dessin = ImageDraw.Draw(image)
    try:
        from PIL import ImageFont
        police = ImageFont.load_default(size=30)
    except TypeError:
        pytest.skip("this Pillow has no scalable default font")
    dessin.text((6, 4), "Score 4070", fill=(0, 0, 0), font=police)
    texte, note = lecteur.lire([np.asarray(image)])[0]
    assert "4070" in texte and "S" not in texte and note > .6
    assert nombres26(texte)[-1][1] == 4070.
    for mot in ("Score", "Lives", "Level", "Points", "Wood", "Time"):
        lettres = Image.new("RGB", (190, 44), (250, 250, 250))
        ImageDraw.Draw(lettres).text((6, 4), mot, fill=(0, 0, 0), font=police)
        lu = lecteur.lire([np.asarray(lettres)])[0][0]
        assert not re.search(r"\d", lu), (mot, lu)       # a label is never read as a number


@pytest.mark.skipif(__import__("importlib").util.find_spec("rapidocr_onnxruntime") is None
                    or __import__("importlib").util.find_spec("onnxruntime") is None,
                    reason="RapidOCR is not installed: the template fallback is tested above")
def test_rapidocr_lit_un_hud_hors_ligne():
    from agent.hud_ocr26 import LecteurRapid26
    from PIL import ImageFont
    image = Image.new("RGB", (1600, 1000), (12, 14, 30))
    dessin = ImageDraw.Draw(image)
    police = ImageFont.load_default(size=34)
    dessin.text((24, 14), "Score 120", fill=(255, 255, 255), font=police)
    dessin.text((1380, 14), "Lives 3", fill=(255, 255, 255), font=police)
    vision = Vision26(1600, 1000)
    data = jpeg(np.asarray(image))
    for i in range(4):
        vision.voir(data, i*SIM_DT26)
    hud = Hud26(vision.mapper, LecteurRapid26())
    for t in (0., .6, 1.2):
        assert hud.poster(data, vision.lignes(), t, True, vision.regions_hud())
        hud.fil.join(20)
        hud.recevoir()
    assert hud.score() == 120. and "lives 3" in hud.texte() and hud.lecteur.nom == "rapidocr-onnx"
    assert hud.lignes_reseau <= 2                            # unchanged lines are not read again


# ---- marks ----

def _menu():
    image = cadre()
    image[60:90, 140:260] = (70, 90, 200)                    # two buttons
    image[130:160, 140:260] = (200, 90, 70)
    image[200:206, 150:250:2] = (240, 240, 240)              # a line of text
    return image


def test_marques_numerotees_et_clic_au_centre():
    vision = Vision26(1600, 1000)
    for i in range(4):
        vision.voir(_menu(), i*SIM_DT26)
    marques = vision.marques()
    assert [k for k, *_ in marques] == [1, 2, 3]
    (_, boite1, xy1, _), (_, _, xy2, _), (_, _, xy3, _) = marques
    assert xy1[1] < xy2[1] < xy3[1]                           # reading order
    x, y = vision.mapper.grille_vers_natif(*xy1)
    assert abs(x-800) <= 6 and abs(y-300) <= 6                # the centre of the first button, native pixels
    brut = vue26(decoder26(jpeg(np.repeat(np.repeat(_menu(), 4, 0), 4, 1)), 2), vision.mapper, 768)
    image, lues = surimprimer26(brut, vision, mode="ui")
    assert set(lues) == {1, 2, 3} and lues[1][0] == xy1 and max(image.size) <= 768
    assert image.size == brut.size and (np.asarray(image) != np.asarray(brut)).any()   # tags on a copy
    propre, rien = surimprimer26(brut, vision, mode="clean")
    assert propre is brut and rien == {}                      # a grid game gets the picture untouched


def test_signatures_mortes_purgees_quand_l_inventaire_change():
    agent, client = _agent(souris=True)
    for i in range(6):
        obs = _obs(i*.2, _menu4(), souris=True)
        agent.step(obs, [])
    vision = agent.vision
    marques = vision.marques()
    assert len(marques) >= 2
    morte = marques[0][3]
    agent.mortes.add(morte)
    assert all(signature != morte for *_, signature in vision.marques(agent.mortes))
    assert len(vision.marques(agent.mortes)) == len(marques)-1
    agent.hud.compteurs["coins"] = Compteur26("coins", 0.)
    agent.hud.compteurs["coins"].valeur = 5.
    agent._lire_hud(_obs(2., _menu4(), souris=True), 2., 0, 0, False, False)
    assert not agent.mortes                                   # what did nothing before may work now


# ---- keys and verbs ----

def test_keystate_exclusion_mutuelle_et_release_all():
    cles = KeyState26()
    assert cles.poser(("ArrowLeft", "ArrowRight")) == ("ArrowRight",)
    assert cles.poser(("a", "ArrowRight", "w", "ArrowDown", "Space")) == ("ArrowRight", "ArrowDown", "Space")
    assert cles.poser(("d", "a")) == ("a",) and cles.poser(("ArrowUp", "ArrowLeft")) == ("ArrowUp", "ArrowLeft")
    assert KeyState26.liberer() == [{"keys": [], "buttons": [], "duration_frames": 1}]


def test_lecture_des_verbes_et_du_langage_brut():
    assert lire26("TO E7") == Ordre26(mouvement=("to", 7), texte="TO E7")
    assert lire26("aim e12; avoid").pointeur == ("aim", 12) and lire26("AIM E12; AVOID").mouvement == ("avoid",)
    assert lire26("CLICK #3").pointeur == ("click", 3)
    assert lire26("GOTO 400 620").mouvement == ("goto", (400, 620))
    assert lire26("AIM E4; hold w+d 300").mouvement == ("keys", ("w", "d"), 300)
    brut = lire26("click 480 520; hold ArrowRight 400")
    assert not brut.macro and [o.nom for o in brut.brut] == ["clic", "tenir"]
    assert lire26("TO E7", macros=False) is None             # the raw arm does not know the verbs
    assert lire26("AIM E4; AVOID", souris=False).pointeur is None
    assert lire26("I think we should go right") is None and lire26("") is None
    assert lire26("TO E7; TO E9").mouvement == ("to", 7)     # one movement verb


def _pilote(joueur=(100., 100.), W=None, objets=()):
    """A pilot with a known player at `joueur` and tracks at `objets` [(x, y, vx, vy, colour)]."""
    vision = Vision26(1600, 1000)
    vision.voir(cadre(), 0.)
    chrono = Chronologie26()
    causal = Causal26(4, chrono)
    causal.W = dict(W or {k: (3.*v[0], 3.*v[1]) for k, v in AXES26.items() if k.startswith("Arrow")})
    pistes = [Piste26(1, joueur[0], joueur[1], 10., 10., 100., (90., 200., 250.), 1., 0., age=20)]
    for i, (x, y, vx, vy, couleur) in enumerate(objets, 2):
        pistes.append(Piste26(i, x, y, 12., 12., 144., couleur, .78, 0., vx=vx, vy=vy, age=20))
    vision.suivi.pistes = pistes
    for p in pistes[1:]:
        vision.especes.classer(p)
    causal.avatar = vision.avatar = 1
    return Pilote26(vision, causal, vision.mapper), vision, causal


FLECHES = ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown")


def test_micro_sequence_5x50_ms_vers_une_cible():
    pilote, vision, _ = _pilote(objets=[(220., 100., 0., 0., (40., 230., 90.))])
    pilote.prendre(lire26("TO E2"), 0.)
    etapes = pilote.piloter(0., FLECHES)
    assert sum(e["duration_frames"] for e in etapes) == PAS26 == 5       # 5 x 50 ms: [0, 250 ms]
    assert all(e["keys"] == ["ArrowRight"] and not e["buttons"] for e in etapes)
    assert all(e["duration_frames"] >= 1 for e in etapes)
    vision.piste(2).y = 220.                                              # the target is now down and right
    assert set(pilote.piloter(.2, FLECHES)[0]["keys"]) == {"ArrowRight", "ArrowDown"}
    vision.piste(1).x, vision.piste(1).y = 219., 219.
    assert pilote.piloter(.4, FLECHES) is None and pilote.raison == "reached" and not pilote.actif


def test_verbe_annule_si_la_cible_disparait_plus_de_deux_images():
    pilote, vision, _ = _pilote(objets=[(220., 100., 0., 0., (40., 230., 90.))])
    pilote.prendre(lire26("TO E2"), 0.)
    vision.piste(2).perdu = 2
    assert pilote.piloter(.5, FLECHES) is not None            # two frames: still followed
    vision.piste(2).perdu = 3
    assert pilote.piloter(.6, FLECHES) is None and pilote.raison == "target lost"
    pilote.prendre(lire26("TO E44"), 1.)
    assert pilote.piloter(1., FLECHES) is None and pilote.raison == "no such entity"


def test_verbe_utilise_w_meme_inverse_et_mesure_les_touches_inconnues():
    normal = {"ArrowLeft": (-3., 0.), "ArrowRight": (3., 0.)}
    pilote, vision, _ = _pilote(W=normal, objets=[(220., 180., 0., 0., (40., 230., 90.))])
    pilote.prendre(lire26("TO E2"), 0.)
    assert set(pilote.piloter(0., FLECHES)[0]["keys"]) == {"ArrowRight", "ArrowDown"}
    vecteurs = pilote._vecteurs(FLECHES+("a", "d", "w", "s"))
    assert set(vecteurs) == set(FLECHES)                      # one family of keys only
    assert vecteurs["ArrowUp"] == (0., -3.) and vecteurs["ArrowDown"] == (0., 3.)    # nominal keys: a prior
    inverse = {"ArrowLeft": (3., 0.), "ArrowRight": (-3., 0.)}
    pilote, vision, causal = _pilote(W=inverse, objets=[(100., 200., 0., 0., (40., 230., 90.))])
    assert set(pilote._vecteurs(FLECHES)) == {"ArrowLeft", "ArrowRight"}             # a key is odd: no prior
    assert pilote.inconnues == ["ArrowUp", "ArrowDown"]
    pilote.prendre(lire26("TO E2"), 0.)
    essais = [tuple(pilote.piloter(.2*i, FLECHES)[0]["keys"]) for i in range(6)]     # the target is straight down
    assert essais[0] in (("ArrowUp",), ("ArrowDown",)) and essais[1] == essais[0]    # one unmeasured key, 0.4 s
    assert {e for e in essais} >= {("ArrowUp",), ("ArrowDown",)}                     # then the other one
    causal.W["ArrowUp"] = (0., 3.)                                                   # measured: up goes down
    vision.piste(1).y = 130.                                                         # and the walk progresses
    assert set(pilote.piloter(2., FLECHES)[0]["keys"]) == {"ArrowUp"}
    cote = _pilote(W=inverse, objets=[(220., 100., 0., 0., (40., 230., 90.))])[0]
    cote.prendre(lire26("TO E2"), 0.)
    assert set(cote.piloter(0., FLECHES)[0]["keys"]) == {"ArrowLeft"}                # the key that really goes right


def test_verbe_attend_un_joueur_qui_clignote_puis_abandonne():
    pilote, vision, causal = _pilote(objets=[(220., 100., 0., 0., (40., 230., 90.))])
    pilote.prendre(lire26("TO E2"), 0.)
    causal.avatar = None
    etapes = pilote.piloter(.1, FLECHES)
    assert etapes and etapes[0]["keys"] == [] and pilote.actif            # hands off, the verb waits
    assert pilote.piloter(.4, FLECHES) is not None
    assert pilote.piloter(.8, FLECHES) is None and pilote.raison == "player not located"


def test_aim_visee_directe_par_defaut_puis_avance_bornee_et_cible_dans_le_roi():
    pilote, vision, _ = _pilote(objets=[(300., 100., 120., 0., (230., 60., 60.))])
    pilote.prendre(lire26("AIM E2"), 0.)
    etapes = pilote.piloter(0., FLECHES)
    assert all(e["buttons"] == ["left"] for e in etapes) and sum(e["duration_frames"] for e in etapes) == 5
    cible = vision.piste(2)
    x0 = vision.mapper.analyse_vers_natif(*cible.prevoir(EFFET26*SIM_DT26))[0]
    assert abs(etapes[0]["x"]-x0) <= 2                        # lead 0: where the target will be when it applies
    assert etapes[-1]["x"] > etapes[0]["x"]                   # and it follows the target sub-step by sub-step
    assert pilote.balistique.vitesse is None
    for i in range(3):                                        # three shots seen leaving the player at 400 px/s
        pilote.balistique.vitesses.append(400.+5*i)
    avec = pilote.piloter(.2, FLECHES)
    assert avec[0]["x"] > etapes[0]["x"]                      # now it leads the target
    assert avance26((0., 0.), (100., 0.), (0., 0.), 400.) == pytest.approx(.25)
    assert avance26((0., 0.), (4000., 0.), (300., 0.), 400.) == AVANCE_MAX26       # bounded at 0.65 s
    assert avance26((0., 0.), (100., 0.), (900., 0.), 400.) == 0.                  # no solution: direct aim
    cible.x, cible.vx = 398., 4000.                           # leaving the game area: the aim stays inside it
    bord = pilote.piloter(.4, FLECHES)
    assert all(0 <= e["x"] <= 1599 and 0 <= e["y"] <= 999 for e in bord)


def test_balistique_trois_tirs_confirmes():
    balistique = Balistique26()
    joueur = Piste26(1, 100., 100., 10., 10., 100., (90., 200., 250.), 1., 0., age=30)
    for i in range(3):
        tir = Piste26(10+i, 130., 100., 4., 4., 16., (255., 255., 200.), 1., 0., vx=400., vy=0., age=4,
                      x0=104., y0=100.)
        assert balistique.vitesse is None
        balistique.observer([joueur, tir], joueur, True)
    assert balistique.vitesse == pytest.approx(400.)
    autre = Balistique26()
    for i in range(3):                                        # things born far from the player are not its shots
        loin = Piste26(20+i, 330., 100., 4., 4., 16., (255., 255., 200.), 1., 0., vx=400., age=4, x0=300., y0=100.)
        autre.observer([joueur, loin], joueur, True)
    assert autre.vitesse is None


def test_avoid_fuit_le_danger_sans_se_coincer_dans_un_coin():
    pilote, vision, causal = _pilote(joueur=(200., 125.), objets=[(260., 125., -120., 0., (230., 60., 60.))])
    pilote.prendre(lire26("AVOID"), 0.)
    choix = pilote.piloter(0., FLECHES)
    touches = set(choix[0]["keys"])
    assert touches and "ArrowRight" not in touches            # never toward what comes
    assert touches & {"ArrowUp", "ArrowDown"}                 # it steps aside rather than racing it
    assert sum(e["duration_frames"] for e in choix) == 5
    coin, vision2, _ = _pilote(joueur=(8., 8.), objets=[(60., 60., -80., -80., (230., 60., 60.))])
    coin.prendre(lire26("AVOID"), 0.)
    touches = set(coin.piloter(0., FLECHES)[0]["keys"])
    assert touches != {"ArrowLeft", "ArrowUp"} and touches    # not deeper into the corner
    pilote.fuite = ("ArrowUp",)
    causal.bloque = 3                                         # pushing up does not move: a wall
    assert set(pilote.piloter(.3, FLECHES)[0]["keys"]) != {"ArrowUp"}
    assert pilote.ttc() < 1.


def test_jeu_discret_un_pas_verifie_a_la_fois_et_murs_mesures():
    grille = Grille26()
    for touche, (dx, dy) in (("ArrowRight", (10., 0.)), ("ArrowDown", (0., 10.))):
        grille.apprendre(touche, dx, dy)
    assert grille.maille() == (10., 10.) and grille.cellule(100., 100.) == (0, 0)
    assert grille.chemin((0, 0), (2, 0), FLECHES) == "ArrowRight"
    grille.mur(100., 100., "ArrowRight")
    assert grille.bloquees(100., 100., FLECHES) == ["ArrowRight"] and grille.bloquees(110., 100., FLECHES) == []
    assert grille.chemin((0, 0), (2, 0), FLECHES) in ("ArrowUp", "ArrowDown")       # around the wall
    pilote, vision, _ = _pilote(objets=[(130., 100., 0., 0., (240., 220., 60.))])
    pilote.discret = True
    pilote.grille = grille
    pilote.prendre(lire26("TO E2"), 0.)
    pas = pilote.piloter(0., FLECHES)
    assert pas[0]["duration_frames"] == 2 and len(pas[0]["keys"]) == 1 and pas[-1]["keys"] == []
    assert pilote.piloter(.2, FLECHES) == []                  # the step is still being verified
    assert taps26(lire26("tap ArrowLeft 2; tap ArrowDown").brut) == ["ArrowLeft", "ArrowLeft", "ArrowDown"]
    assert taps26(lire26("tap ArrowLeft 9").brut) == ["ArrowLeft"]*5                # 1 to 5 steps
    assert taps26(lire26("hold ArrowLeft 300").brut) is None


def test_sondes_passives_d_abord():
    sondes = Sondes26("Arrows move. Press X to dash, Space jumps.", FLECHES, False)
    assert sondes.touches[:2] == ["x", "Space"]
    sondes.effet(12)
    assert sondes.proposer(3., jeu_s=3., stagnation_s=30., ttc=9.) is None   # 0-8 s and the game answers: nothing
    for _ in range(3):
        sondes.effet(0)
    sonde = sondes.proposer(9., jeu_s=9., stagnation_s=1., ttc=9.)
    assert sonde and sonde[0].nom == "tenir" and sonde[0].ms == 500          # input dynamics after three no-effects
    assert sondes.proposer(9.5, jeu_s=9.5, stagnation_s=12., ttc=1.) is None  # a contact is near: no affordance probe
    essai = sondes.proposer(20., jeu_s=20., stagnation_s=12., ttc=5.)
    assert essai and essai[0].touches == ("x",)
    assert sondes.proposer(22., jeu_s=22., stagnation_s=14., ttc=5.) is None  # one key every 5 s at most
    assert sondes.proposer(25.5, jeu_s=25., stagnation_s=17., ttc=5.)[0].touches == ("Space",)


# ---- the agent ----

class FauxClient:
    def __init__(self, reponses=None):
        self.reponses = list(reponses or [])
        self.appels = []
        self.retard = None

    def demander(self, messages, role, t, *, jetons, reflexion=0):
        self.appels.append((role, t, messages, jetons, reflexion))
        if self.retard is not None:
            self.retard.wait(5)
        if role == "coach":
            return "STATE: playing\nPLAN: Reach the nearest pickup and check the counter.", False
        return (self.reponses.pop(0) if self.reponses else "hold ArrowRight 300"), False


def _menu4():
    return np.repeat(np.repeat(_menu(), 4, axis=0), 4, axis=1)


def _obs(t, image=None, *, souris=False, left=0., keys=(), retour=None, frames=None, frame=None):
    image = _menu4() if image is None else image
    data = jpeg(image)
    controles = "Arrow keys move. Press Enter to start." + (" Click the buttons with the mouse." if souris else "")
    return SimpleNamespace(image=data, elapsed_s=t, program_left_s=left, held={"keys": list(keys), "buttons": []},
                           last_action=retour if retour is not None else {"ok": True}, frames=frames or [(t, data)],
                           frame=frame, info={"width": image.shape[1], "height": image.shape[0], "fps": 20,
                                              "grid_frames": 4, "controls": controles,
                                              "description": "Collect what scores and avoid what hurts."})


def _agent(reponses=None, *, souris=False, macros=True):
    client = FauxClient(reponses)
    agent = AgentPhase26(client, macros26=macros)
    agent.step(_obs(0., souris=souris), [])
    return agent, client


def _attendre(agent, slot="job"):
    fil = getattr(agent, slot).fil
    if fil is not None:
        fil.join(5)


def test_prefixe_stable_a_l_octet_et_racine_commune_menu_play():
    agent, client = _agent()
    image = jpeg(_menu4())
    m1, _ = agent._messages(image, 1.)
    m2, _ = agent._messages(image, 1.2)                       # the next turn, nothing new in the log
    assert sha256(prefixe26(m1)).hexdigest() == sha256(prefixe26(m2)).hexdigest()
    assert m1[1]["content"][-1]["type"] == "image_url" and len(m1[1]["content"]) == 2   # one picture, last
    assert "MEASURED NOW:" in m1[1]["content"][0]["text"] and m1[1]["content"][0]["text"].endswith("Your commands:")
    agent._ouvrir("hold ArrowRight 300", 1.2, "brut")
    agent._clore(1.6)
    m3, _ = agent._messages(image, 1.8)
    avant, apres = prefixe26(m2), prefixe26(m3)
    assert apres.startswith(avant) and len(apres) > len(avant)             # the log only grows: append-only
    menu = m3[0]["content"]
    agent.etat = "playing"
    m4, _ = agent._messages(image, 2.)
    assert m4[0]["content"] == menu                                         # system + brief: the same bytes
    assert "MODE: MENU" in m3[1]["content"][0]["text"] and "MODE: PLAY" in m4[1]["content"][0]["text"]
    assert not re.search(r"\d+\.\d+s|t=\d", m4[1]["content"][0]["text"].split("MEASURED NOW:")[0])   # no clock in the prefix


def test_amorce_du_prefixe_stable_pour_le_point_de_reprise_du_moteur():
    agent, client = _agent()
    _attendre(agent, "amorce")
    amorces = [a for a in client.appels if a[0] == "prime"]
    assert len(amorces) == 1 and amorces[0][3] == 1           # one token: only the resume point is wanted
    messages = amorces[0][2]
    image = jpeg(_menu4())
    acteur, _ = agent._messages(image, .2)
    texte = messages[1]["content"][0]["text"]
    assert messages[0]["content"] == acteur[0]["content"]     # the same system text and brief
    assert len(messages[1]["content"]) == 1 and acteur[1]["content"][0]["text"].startswith(texte)   # a prefix, no picture
    agent.amorce.prendre()
    agent.step(_obs(1.2), [])
    agent.step(_obs(1.4), [])
    assert len([a for a in client.appels if a[0] == "prime"]) == 1                   # nothing changed: not sent again
    agent.playbook = "PLAN: a new plan from the coach."
    agent._amorcer(4.)
    _attendre(agent, "amorce")
    assert len([a for a in client.appels if a[0] == "prime"]) == 2                   # a new playbook: a new point
    agent.amorce.prendre()
    agent.journal.extend(f"hold ArrowRight {i} -> YOU moved +{i},+0\n" for i in range(300, 330))
    agent._amorcer(8.)
    _attendre(agent, "amorce")
    assert len([a for a in client.appels if a[0] == "prime"]) == 3                   # the log grew by many lines
    agent.amorce.prendre()
    agent.cache_vu, agent.amorce_mesuree = (1000, 64), True                          # the engine kept almost nothing
    agent._amorcer(15.)
    _attendre(agent, "amorce")
    assert agent.causes_episode["amorces_decalees"] == 1 and agent.amorce_variante == 1
    dernier = [a for a in client.appels if a[0] == "prime"][-1][2][1]["content"][0]["text"]
    assert dernier == agent._entete(15.)                      # the point is moved by leaving the turn's first lines out


def test_direction_conservee_pendant_un_tap_et_apres_lui():
    from agent.phase26 import continuites26
    programme, ponts = continuites26(lire26("hold ArrowRight; tap Space").brut)
    assert ponts == 1 and [(o.nom, o.touches, o.ms) for o in programme] == [
        ("tenir", ("ArrowRight",), None), ("tenir", ("ArrowRight", "Space"), 100), ("tenir", ("ArrowRight",), None)]
    programme, ponts = continuites26(lire26("hold ArrowRight 300; tap Space; hold ArrowRight 300").brut)
    assert ponts == 1 and programme[1].touches == ("ArrowRight", "Space") and programme[-1].ms is None
    assert continuites26(lire26("tap Space; tap Enter").brut) == (list(lire26("tap Space; tap Enter").brut), 0)
    agent, _ = _agent()
    agent.etat, agent.autonome_jusque = "playing", 99.
    action = agent._envoyer_brut(list(lire26("hold ArrowRight; tap Space").brut), None, 1., "actor")
    pas = action.params["steps"]
    assert all("ArrowRight" in s["keys"] for s in pas[:-1]) and any("Space" in s["keys"] for s in pas)
    assert pas[-2]["keys"] == ["ArrowRight"] and pas[-2]["duration_frames"] >= 13      # it runs on after the jump
    assert action.meta["commande26"] == "hold ArrowRight; tap Space" and agent.maintien is not None


def test_journal_draine_par_blocs_et_lignes_bornees():
    agent, _ = _agent()
    for i in range(40):
        agent._ouvrir(f"hold ArrowRight {300+i}", float(i), "brut")
        agent._clore(i+.5)
    assert 12 <= len(agent.journal) <= 24                     # calm game: blocks of 12 turns
    assert all(len(ligne) <= 170 and ligne.endswith("\n") for ligne in agent.journal)
    assert agent.causes_episode["journal_draines"] >= 1
    longueurs = []
    for i in range(40, 60):
        agent._ouvrir(f"hold ArrowRight {300+i}", float(i), "brut")
        agent._clore(i+.5)
        longueurs.append(len(agent.journal))
    assert sum(b < a for a, b in zip(longueurs, longueurs[1:])) <= 2      # the prefix changes rarely
    agent._ouvrir("hold ArrowRight 9", 70., "brut")
    agent._clore(70.5)
    n = len(agent.journal)
    for i in range(5):                                        # the same command with the same result: one line
        agent._ouvrir("hold ArrowRight 9", 71.+i, "brut")
        agent._clore(71.5+i)
    assert len(agent.journal) == n and agent.repete == 5


def test_playbook_fige_au_plus_une_fois_toutes_les_15_s():
    agent, _ = _agent()
    agent.playbook, agent.playbook_t = "PLAN: first", 10.
    agent.playbook_attente = "PLAN: second"
    assert "PLAN: first" in agent._entete(18.) and "PLAN: second" not in agent._entete(24.9)
    assert "PLAN: second" in agent._entete(25.1) and agent.playbook_attente is None


def test_budget_visuel_exclusif_et_format_d_image():
    agent, _ = _agent(souris=True)
    assert agent._mode_image(1.) == ("ui", 768, False)        # a menu with a mouse: marks only
    agent.etat = "playing"
    assert agent._mode_image(1.) == ("ui", 768, False)        # a calm interface without a located player
    agent.causal.avatar = 1
    assert agent._mode_image(1.) == ("clean", 1024, False)    # a calm grid: a clean picture
    agent.autonome_jusque = 30.
    assert agent._mode_image(1.) == ("realtime", 768, True)   # real time with a pointer
    clavier, _ = _agent()
    clavier.etat, clavier.autonome_jusque = "playing", 30.
    assert clavier._mode_image(1.) == ("realtime", 576, True)  # arcade: one small picture
    assert image26(Image.new("RGB", (64, 40)), fluide=True)["image_url"]["url"].startswith("data:image/jpeg")
    assert image26(Image.new("RGB", (64, 40)), fluide=False)["image_url"]["url"].startswith("data:image/png")


def test_requete_acteur_sans_schema_et_jetons_bornes():
    envois = []

    def ouvrir(requete, timeout):
        envois.append((json.loads(requete.data), dict(requete.header_items()), timeout))
        corps = json.dumps({"choices": [{"message": {"content": "TO E3"}, "finish_reason": "stop"}]}).encode()
        return SimpleNamespace(read=lambda: corps, status=200, __enter__=lambda s: s, __exit__=lambda *a: False)

    class Contexte:
        def __init__(self, data):
            self.data = data

        def read(self):
            return self.data

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    client = Client26(ouvrir=lambda r, timeout: (envois.append((json.loads(r.data), dict(r.header_items()), timeout)),
                                                 Contexte(json.dumps({"choices": [{"message": {"content": "TO E3"},
                                                                                   "finish_reason": "stop"}]}).encode()))[1])
    assert client.demander([{"role": "user", "content": "x"}], "actor", 1.2, jetons=JETONS_MACRO26,
                           ligne=True) == ("TO E3", False, (None, None))
    data, entetes, _ = envois[0]
    assert data["max_tokens"] == 24 and JETONS_BRUT26 == 48 and data["stop"] == ["\n"]   # one line, no more
    assert "response_format" not in data and "json_schema" not in json.dumps(data) and "tools" not in data
    assert data["chat_template_kwargs"] == {"enable_thinking": False} and "custom_params" not in data
    assert entetes["X-gga-phase22-role"] == "actor" and float(entetes["X-gga-observation-time"]) == 1.2
    client.demander([{"role": "user", "content": "x"}], "coach", 3., jetons=420, reflexion=200)
    assert envois[1][0]["chat_template_kwargs"] == {"enable_thinking": True}
    assert envois[1][0]["custom_params"] == {"thinking_budget": 200} and "stop" not in envois[1][0]
    assert isinstance(Client26().ouvrir, Connexion26)         # keep-alive by default


def test_verbe_joue_en_micro_sequences_et_release_all_sur_interruption():
    agent, client = _agent(["TO E2"])
    agent.etat = "playing"
    agent.autonome_jusque = 99.
    agent.causal.W = {k: (3.*v[0], 3.*v[1]) for k, v in AXES26.items() if k.startswith("Arrow")}
    agent.vision.suivi.pistes = [Piste26(1, 100., 100., 10., 10., 100., (90., 200., 250.), 1., 0., age=20),
                                 Piste26(2, 220., 100., 12., 12., 144., (40., 230., 90.), .78, 0., age=20)]
    agent.causal.avatar = agent.vision.avatar = 1
    agent.pilote.prendre(lire26("TO E2"), 1.)
    etapes = agent.pilote.piloter(1., agent.directions)
    action = agent._sequence(etapes, "verbe", "TO E2")
    assert action.tool == "sequence" and sum(s["duration_frames"] for s in action.params["steps"]) == 5
    assert all(s["duration_frames"] >= 1 for s in action.params["steps"])   # never an isolated 50 ms action
    assert agent._changer("over", 2.)                         # game over: Interrupt Guard
    agent.pilote.finir("screen changed")
    liberer = agent._sequence(KeyState26.liberer(), "release_all", "RELEASE_ALL")
    assert liberer.params == {"steps": [{"keys": [], "buttons": [], "duration_frames": 1}]}
    assert not agent.pilote.actif and agent.causal.avatar is None


def test_interruption_relache_tout_dans_la_boucle():
    agent, client = _agent()
    agent.hud.fermer()
    agent.hud.recevoir()
    agent.hud.du = lambda *a, **k: False                     # no new read during this test
    agent.etat = "playing"
    agent.jeu_t = 0.
    agent.hud.mots = frozenset({"game", "over", "press"})
    agent.hud.t_lecture = 3.
    agent.fin_absents[frozenset({"game", "over"})] = 2        # two reads made in play did not show these words
    agent.vision.change_t = 0.
    for i in range(4):
        action = agent.step(_obs(3.+.2*i, keys=("ArrowRight",), left=.4), [])
        if action.meta.get("phase26") == "release_all":
            break
    assert action.meta["phase26"] == "release_all" and action.params["steps"][0]["keys"] == []
    assert agent.etat == "over" and agent.causes_episode["release_all"] == 1


def _en_jeu(agent, client, t=4.):
    """An agent in play whose model, HUD reads and probes are silent: the loop alone is under test."""
    _attendre(agent)
    agent.job.prendre()
    client.retard = __import__("threading").Event()
    agent.hud.fermer()
    agent.hud.recevoir()
    agent.hud.du = lambda *a, **k: False
    agent.sondes.proposer = lambda *a, **k: None
    agent.etat, agent.jeu_t, agent.retour_t = "playing", t, t
    return agent


def _pas(agent, t, scene):
    """One grid step fed with its four frames, as the SDK gives them."""
    frames = [(round(t-.05*k, 2), jpeg(np.repeat(np.repeat(scene(t-.05*k), 4, axis=0), 4, axis=1))) for k in (3, 2, 1, 0)]
    obs = _obs(t, np.repeat(np.repeat(scene(t), 4, axis=0), 4, axis=1), frames=frames)
    return agent.step(obs, [])


def test_animation_d_un_pas_n_est_pas_un_jeu_temps_reel():
    agent, client = _agent()
    _en_jeu(agent, client)
    glisse = lambda t: 100+60*min(max(t-5.2, 0.), .4)         # the piece slides for 0.4 s after the step, then rests
    seul = lambda t: 60+40*max(t-7., 0.)                      # from 7 s on, another thing moves by itself
    scene = lambda t: carre(carre(cadre(), seul(t), 60, 12, (230, 40, 40)), glisse(t), 150, 12, (90, 200, 250))
    for i in range(4):
        _pas(agent, 4.4+.2*i, scene)                          # a still board
    agent.t_envoi = 5.                                        # a step is sent at 5.0 s
    for i in range(9):
        _pas(agent, 5.2+.2*i, scene)
    assert not agent._temps_reel(6.8) and agent.autonome_jusque < 0      # its own animation: still turn by turn
    for i in range(5):
        _pas(agent, 7.+.2*i, scene)
    assert agent._temps_reel(7.8)                             # motion with no input for 0.8 s: the game runs


def test_mouvement_ininterrompu_sous_les_touches_est_un_jeu_temps_reel():
    agent, client = _agent()
    _en_jeu(agent, client)
    scene = lambda t: carre(cadre(), 60+40*(t-4.), 60, 12, (230, 40, 40))     # something never stops moving
    for i in range(12):
        agent.t_envoi = 4.4+.2*i                              # an input at every decision: never at rest
        _pas(agent, 4.4+.2*i, scene)
        if i == 4:
            assert not agent._temps_reel(4.4+.2*i)            # one second of motion: still a step's animation
    assert agent._temps_reel(6.6)                             # unbroken for more than 1.6 s: the game runs


def test_route_abandonnee_quand_le_jeu_se_revele_temps_reel():
    agent, client = _agent()
    _en_jeu(agent, client)
    agent.file.extend(["ArrowRight", "ArrowRight"])
    agent.attente_pas = ("ArrowRight", None, None, 4.)
    agent.autonome_jusque = 99.                               # things move by themselves after all
    agent.step(_obs(4.4), [])
    assert not agent.file and agent.attente_pas is None and agent.causes_episode["routes_abandonnees"] == 1
    assert agent.job.future is not None                       # the model is asked again at once


def test_pas_de_sonde_tant_qu_un_pas_de_route_attend_sa_verification():
    agent, client = _agent()
    _en_jeu(agent, client)
    agent.sondes.proposer = lambda *a, **k: [Op21("tenir", touches=("ArrowLeft",), ms=500)]
    agent.file.append("ArrowRight")
    agent.attente_pas = ("ArrowRight", None, None, 4.4)       # sent 0.2 s ago: too early to judge
    action = agent.step(_obs(4.6), [])
    assert action.meta["phase26"] == "attente" and agent.attente_pas is not None


def _lire(agent, t, *mots):
    agent.hud.mots, agent.hud.t_lecture = frozenset(mots), t


def test_fin_de_partie_seulement_quand_ses_mots_apparaissent():
    agent, client = _agent()
    _en_jeu(agent, client, 3.)
    agent.vision.change_t = 0.
    for i in range(16):                                       # a help line "(R: restart)" read every second
        if i % 5 == 0:
            _lire(agent, 3.6+.2*i, "score", "garden", "r", "restart")
        agent.step(_obs(3.6+.2*i), [])
    assert agent.etat == "playing" and not agent.causes_episode["morts"]
    _lire(agent, 7., "score", "garden", "r", "restart", "game", "over")
    for i in range(3):
        agent.step(_obs(7.+.2*i), [])
    assert agent.etat == "over" and agent.fin_cause == frozenset({"game", "over"})


def test_mots_de_fin_sous_lesquels_la_partie_continue_sont_une_aide():
    agent, client = _agent()
    _en_jeu(agent, client, 3.)
    agent.vision.change_t = 0.
    agent.fin_absents[frozenset({"restart"})] = 2             # a read or two missed the help line
    _lire(agent, 3.4, "restart")
    for i in range(3):
        agent.step(_obs(3.6+.2*i), [])
    assert agent.etat == "over"
    agent.causal.avatar = 7                                   # found again by its look alone: not a proof of play
    assert agent._etat(4.2, 0) is False and agent.etat == "over"
    agent.causal.jugement = SimpleNamespace(r2=.9)            # its keys move it again: the game runs
    assert agent._etat(4.4, 0) and agent.etat == "playing"
    agent.causal.avatar = agent.causal.jugement = None
    _lire(agent, 5., "restart")                               # the same words, read 0.6 s into the new play
    for i in range(3):
        agent.step(_obs(5.+.2*i), [])
    assert agent.etat == "playing" and frozenset({"restart"}) in agent.fin_ignores


def test_reponse_perimee_rejetee_quand_un_contact_approche():
    agent, client = _agent()
    _attendre(agent)
    agent.job.prendre()
    agent.etat = "playing"
    agent.job.contexte, agent.job.future = (agent.episode_uid, agent.epoque, 1., {}), __import__(
        "concurrent.futures").futures.Future()
    agent.job.future.set_result((("hold ArrowRight 300", False), 700.))
    assert agent._recevoir(1.+PERIME_S26+.1, ttc=.5, calme=False) is None      # 0.75 s old, contact in 0.5 s
    assert agent.causes_episode["reponses_perimees"] == 1 and agent.causes_episode["perimees_contact"] == 1
    agent.job.contexte, agent.job.future = (agent.episode_uid, agent.epoque, 1., {}), __import__(
        "concurrent.futures").futures.Future()
    agent.job.future.set_result((("hold ArrowRight 300", False), 700.))
    assert agent._recevoir(1.75, ttc=5., calme=False) is not None              # no contact near: it is played
    agent.job.contexte, agent.job.future = (agent.episode_uid, agent.epoque-1, 1., {}), __import__(
        "concurrent.futures").futures.Future()
    agent.job.future.set_result((("hold ArrowRight 300", False), 100.))
    assert agent._recevoir(1.2, ttc=5., calme=False) is None                   # sent before a scene break


def test_declenchement_rtc_borne():
    agent, _ = _agent()
    for p75, attendu in ((.05, .22), (.20, .30), (.90, .50)):
        agent.p75 = p75
        assert agent.declenchement() == pytest.approx(attendu)
    agent.p75 = .25
    action = agent._envoyer_brut([Op21("tenir", touches=("ArrowRight",))], None, 1., "actor")
    tenue = action.params["steps"][0]["duration_frames"]*50
    assert tenue >= (agent.declenchement()+.25)*1000           # the open hold outlasts the next reply


def test_reload_purge_l_espace_et_garde_les_regles():
    agent, _ = _agent()
    agent.etat = "playing"
    agent.causal.W = {"ArrowRight": (3., 0.)}
    agent.causal.preuves = {"ArrowRight": (1, 0)}
    agent.memoire.integrer({"PLAN": "Collect the green pickups."}, 1.)
    agent.vision.especes.gain(0)
    agent.pilote.grille.mur(100., 100., "ArrowUp")
    agent.causal.avatar = agent.vision.avatar = 7
    pistes = len(agent.vision.suivi.pistes)
    agent.step(_obs(5., retour={"ok": True, "dropped": [{"tool": "sequence", "code": "reload", "reason": "x"}]}), [])
    assert agent.causes_episode["rechargements"] == 1 and agent.etat == "menu"
    assert agent.causal.avatar is None and agent.vision.avatar is None        # places are void
    assert agent.causal.W == {"ArrowRight": (3., 0.)} and agent.causal.preuves  # what was learned stays
    assert agent.memoire.champs["PLAN"] and agent.vision.especes.bonus(0)
    assert agent.index_partie == 1                                            # a reload is not another game
    uid = agent.episode_uid
    agent.step(_obs(5.2, retour={"ok": False, "error": "ValueError"}), [])
    assert agent.episode_uid == uid and agent.causes_episode["actions_refusees"] == 1
    assert agent.causes_episode["rechargements"] == 1                         # refused is not restarted


def test_cinq_jeux_enchaines_etanches():
    agent, client = _agent()
    uids, visions = [], []
    retard = __import__("threading").Event()
    for jeu in range(5):
        for i in range(4):
            agent.step(_obs(.2*i if jeu else .2*(i+1), carre(_menu4(), 40+60*jeu, 400, 40)), [])
        uids.append(agent.episode_uid)
        visions.append(agent.vision)
        agent.memoire.integrer({"PLAN": f"plan of game {jeu}"}, 1.)
        agent.journal.append(f"line of game {jeu}\n")
        agent.causal.W["ArrowRight"] = (float(jeu+1), 0.)
        agent.hud.compteurs["score"] = Compteur26("score", 0.)
        if jeu == 2:                                          # an answer still in flight when the game changes
            _attendre(agent)
            agent.job.prendre()
            client.retard = retard
            client.reponses = ["TO E99"]
            agent.job.lancer((agent.episode_uid, agent.epoque, 1., {}), client.demander, [], "actor", 1., jetons=24)
            tardif = agent.job.future
    assert uids == sorted(set(uids)) and len(uids) == 5 and agent.index_partie == 5
    assert len({id(v) for v in visions}) == 5
    assert agent.memoire.champs.get("PLAN") == "plan of game 4" and agent.journal == ["line of game 4\n"]
    retard.set()
    tardif.result(5)
    agent.job.contexte, agent.job.future = (uids[2], 0, 1., {}), tardif        # the late answer of game 3
    assert agent._recevoir(1.2, ttc=9., calme=False) is None
    assert agent.causes_episode["reponses_autre_episode"] == 1
    nouveau = AgentPhase26(FauxClient())
    nouveau.step(_obs(0.), [])
    assert not nouveau.causal.W and nouveau.hud.compteurs == {} and nouveau.journal == []


def test_step_ne_leve_jamais_et_compte_ses_erreurs():
    agent, _ = _agent()
    action = agent.step(SimpleNamespace(image=b"not an image", elapsed_s=1., info={}, frames=[], held={},
                                        program_left_s=0., last_action={}, frame=None), [])
    assert action.tool == "skip" and action.meta == {"phase26": "erreur"}
    assert agent.statistiques["exceptions"] == 1 and agent.erreurs
    bilan = agent.bilan26()
    assert set(bilan) == {"statistiques", "cpu_ms", "ocr", "controle", "cache", "erreurs"}
    json.dumps(bilan)


def test_faits_mesures_sans_supposition():
    agent, _ = _agent(souris=True)
    for i in range(1, 5):
        agent.step(_obs(.2*i, souris=True), [])
    _attendre(agent)
    messages, marques = agent._messages(jpeg(_menu4()), 1.)
    texte = messages[1]["content"][0]["text"]
    faits = texte.split("MEASURED NOW:")[1]
    assert "STATE: menu" in faits and "MARKS: [1]" in faits and marques
    assert "PLAYBOOK (the coach's guesses)" in texte.split("MEASURED NOW:")[0]
    agent.etat = "playing"
    faits = "\n".join(agent._faits(2., {}))
    assert "YOU: unknown (press" in faits                    # nothing is asserted about a player not located
    agent.causal.preuves = {"ArrowLeft": (1, 0), "ArrowRight": (-1, 0)}
    assert "KEYS: ArrowLeft->RIGHT [INVERTED]" in "\n".join(agent._faits(2., {}))
    assert not agent.fixe.count("MEASURED NOW")


# ---- assembly and hygiene ----

def test_source_autonome_des_deux_bras():
    core, macro = code_bras26("26a-core"), code_bras26("26a-macro")
    assert core != macro and BRAS26 == {"26a-core": False, "26a-macro": True}
    assert "macros26=False" in core and "macros26=True" in macro
    assert code_bras26("26a-final") in (core, macro)
    for source in (core, macro):
        assert "from agent." not in source and "import agent" not in source
        assert source.count("class AgentPhase26") == 1 and source.rstrip().endswith("macros26=" + (
            "False)" if source is core else "True)"))
    assert MODULES26[-1] == "phase26.py"


def test_fichiers_des_phases_precedentes_intacts():
    import subprocess
    figes = ["agent/phase10.py", "agent/phase11.py", "agent/phase14b.py", "evaluation/score_public_phase13.py",
             "evaluation/phase14_banc.py", "agent/phase21.py", "agent/phase22.py", "agent/phase23.py",
             "agent/final23.py", "agent/phase24.py", "agent/final24.py", "agent/phase25.py", "agent/perception25.py",
             "agent/memoire25.py"]
    try:
        sortie = subprocess.run(["git", "diff", "--name-only", "6852253", "--", *figes], cwd=RACINE, text=True,
                                capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        pytest.skip("git is not available")
    if sortie.returncode:
        pytest.skip("the reference revision is not in this checkout")
    assert sortie.stdout.strip() == ""


def test_aucune_chaine_des_quatorze_jeux_dans_l_agent():
    from evaluation.banc_elargi20 import JEUX20
    from evaluation.banc_elargi22 import JEUX22
    interdits = {"asteroid_capitalist", "asteroid capitalist", "blarglike", "cavebots", "off_line", "offline game"}
    for nom, jeu in {**JEUX20, **JEUX22}.items():
        interdits.update({nom, jeu["title"].lower()})
    assert len([m for m in interdits if "20" in m or "22" in m]) == 10
    for fichier in ("vision26.py", "hud_ocr26.py", "controle26.py", "phase26.py"):
        source = (RACINE/"agent"/fichier).read_text(encoding="utf-8").lower()
        trouves = sorted(m for m in interdits if m in source)
        assert not trouves, (fichier, trouves)
        assert not re.search(r"#[0-9a-f]{6}\b", source), fichier          # no colour of a game
        assert "todo" not in source and "fixme" not in source


def test_budget_exact_sur_le_tokenizer_125b():
    modele = Path(os.environ.get("GGA_TOKENIZER", RACINE.parent/"travail-phase22"/"tokeniseur-exact"))
    if not (modele/"tokenizer.json").is_file():
        pytest.skip("the 125B tokenizer is not on this machine")
    pytest.importorskip("tokenizers")
    pytest.importorskip("jinja2")
    from evaluation.validation_phase26 import jetons26
    for bras in ("26a-core", "26a-macro"):
        mesure = jetons26(code_bras26(bras), modele)
        assert mesure["marge_a20_min"] >= 4500, (bras, mesure["marge_a20_min"])
        acteur = [a for a in mesure["appels"] if a["role"].startswith("actor")]
        assert all(a["sortie_max"] in (24, 48) for a in acteur)
        assert max(a["total"] for a in mesure["appels"] if a["role"].startswith("coach")) <= 2800
