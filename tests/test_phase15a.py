import json
from statistics import median
from time import perf_counter

import numpy as np
import pytest
from PIL import Image
pytest.importorskip("gga.protocol")
from gga.protocol import tools, validate

from agent.autopilot15 import (
    Controle15, EtatPilotage15, Geometrie15, Programme15, annoter15, chemin15, clusters15,
    compiler15, composantes15, geometrie15, intention15, lire15, reparer15, schema15, verifier_replay15,
)
from agent.phase13b import capacites13b


COULEURS = {"fond": (12, 14, 14), "avatar": (28, 205, 163), "but": (223, 65, 38),
            "mur": (143, 140, 147), "danger": (248, 210, 38)}
TOUCHES = ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight")


def scene(depart=(2, 3), but=(7, 3), danger=None, *, mur=True):
    im = np.empty((64, 96, 3), dtype=np.uint8)
    im[:] = COULEURS["fond"]
    if mur:
        im[:32, 41:47] = COULEURS["mur"]
        im[1::8, :] = (29, 26, 28)
        im[:, 1::8] = (29, 26, 28)
    for nom, xy in (("avatar", depart), ("but", but), ("danger", danger)):
        if xy is not None:
            x, y = (coord * 8 + 3 for coord in xy)
            im[y:y+5, x:x+5] = COULEURS[nom]
    return im


def identifiants():
    frames = [scene(depart=(x, 3), danger=(9, 1)) for x in (1, 2, 3)]
    c = clusters15(frames)
    return c, {role: min(c, key=lambda row: np.linalg.norm(np.asarray(row.rgb_median) - couleur)).identifiant
               for role, couleur in COULEURS.items() if role != "fond"}


def test_composantes_separent_les_ilots_et_reunissent_un_detour():
    r = composantes15(np.array([[0,0,1,1], [1,0,1,0], [0,0,0,1]], dtype=np.uint8))
    assert r[0,0] == r[2,2] and r[1,3] != r[0,0] and r[0,2] == r[1,2]


def test_clusters_vraies_couleurs_annotation_et_cpu():
    frames = [scene(depart=(x, 3), danger=(9, 1)) for x in (1, 2, 3)]
    c, ids = identifiants()
    avatar = next(v for v in c if v.identifiant == ids["avatar"])
    assert avatar.rgb_median == COULEURS["avatar"] and avatar.moving and avatar.count == 1
    assert len(c) <= 12 and [x.identifiant for x in c] == [f"C{i}" for i in range(len(c))]
    rgb = Image.fromarray(frames[-1])
    assert not np.array_equal(np.asarray(annoter15(rgb, c)), np.asarray(rgb))
    times = []
    for _ in range(12):
        t = perf_counter()
        clusters15(frames)
        times.append(1000*(perf_counter()-t))
    assert median(times) < 5.


def test_grille_idle_et_periodicite():
    f = [scene(depart=(x, 3)) for x in (1, 2, 3)]
    g = geometrie15(f, [(False, .0)] * 3 + [(True, .01)])
    assert g.discret and g.step_px == (8., 8.)
    assert geometrie15(f, [(False, .007)] * 3 + [(True, .01)]).discret is False


def test_bfs_court_et_frontieres_et_validation_sdk():
    murs = np.zeros((7, 7), dtype=bool)
    murs[:4, 3] = True
    assert chemin15(murs, (1, 1), {(5, 1)}, set())[1]
    c, i = identifiants()
    p = Programme15("grid_bfs", i["avatar"], (i["but"],), (), (i["mur"],), TOUCHES)
    g = Geometrie15((0,0,96,64),(8.,8.),True)
    plan, preuves = intention15(p, c, scene(), g, EtatPilotage15())
    assert 2 <= len(plan) <= 4 and preuves["vers_but"]
    p2 = Programme15("grid_bfs", i["avatar"], (), (), (i["mur"],), TOUCHES)
    plan2, preuves2 = intention15(p2, c, scene(but=None), g, EtatPilotage15())
    assert plan2 and preuves2["trajet_bfs"] and not preuves2["vers_but"]
    cap, ops = capacites13b("Move with the arrow keys, press Space to interact.", "", tools(960,640))
    a = compiler15(p, plan, cap, ops, 960,640)
    assert all(s["duration_ms"]==50 and s["keys"]==[] for s in a.params["steps"][1::2])
    validate(a.tool, a.params, 960,640)


def test_reflexe_esquive_et_evenements_reveil():
    c, i = identifiants()
    p = Programme15("reflex_action", i["avatar"], (), (i["danger"],), (), TOUCHES)
    plan, preuve = intention15(p, c, scene(danger=(3, 3)), None, EtatPilotage15())
    assert plan == ("ArrowLeft",) and preuve["ancre"]
    a = Controle15(p, c, None, 0., 0.)
    x = scene()
    assert a.tick(x, 1., .3, "PLAYING")[1]=="transition"
    assert a.tick(x, 1., .01, "GAME_OVER")[1]=="menu_ou_fin"
    assert a.tick(x, 4.5, .0, "PLAYING")[1]=="ecran_fige"
    assert a.tick(x, 45., .05, "PLAYING")[1]=="timeout"
    v = Controle15(p, c, None, 0., 0.)
    vide = scene(depart=None)
    for t in (.2, .4):
        assert v.tick(vide, t, .01, "PLAYING")[1] is None
    assert v.tick(vide, .6, .01, "PLAYING")[1]=="ancre_absente"


def test_programme_rejette_inventions_et_repare():
    c, i = identifiants()
    p={"mode":"reflex_action","avatar_id":i["avatar"],"target_ids":[i["but"]],
       "hazard_ids":[],"move_keys":dict(zip(("up","down","left","right"),TOUCHES)),"aim_pointer":"none"}
    mauvais = json.dumps({**p,"avatar_id":"C77"})
    assert schema15(c, TOUCHES, ())["oneOf"][1]["properties"]["aim_pointer"]["enum"] == ["none"]
    with pytest.raises(ValueError):
        lire15(mauvais,c,TOUCHES,())
    with pytest.raises(ValueError):
        lire15(json.dumps({**p,"aim_pointer":"c"}),c,TOUCHES,())
    appels=[]
    def proposer(diagnostic, precedent):
        appels.append((diagnostic,precedent))
        return mauvais if len(appels)==1 else json.dumps(p)
    cap, ops = capacites13b("Use the arrow keys.", "", tools(960,640))
    frames = [scene(but=b) for b in [(1,3),(7,3),(2,5),(7,1),(7,4),(1,1),(1,6)]]
    def verifier(programme):
        return verifier_replay15(programme,c,frames,None,lambda p,plan: compiler15(p,plan,cap,ops,960,640),
                                 lambda a: validate(a.tool,a.params,960,640))
    programme, executions = reparer15(proposer,verifier,c,TOUCHES,())
    assert programme and len(executions)==2 and executions[-1]["valide"]
    assert executions[-1]["ancrages"]==7 and executions[-1]["actions_distinctes"]>=2
    assert appels[1][0] and appels[1][1]==mauvais


def test_lien_cuda_vers_le_pilote_reel(tmp_path, monkeypatch):
    from evaluation import phase15a_gpu as gpu
    pilote = tmp_path/"libcuda.so.1"
    pilote.write_bytes(b"pilote")
    monkeypatch.setattr(gpu.subprocess, "check_output", lambda *a, **k:
                        f"\tlibcuda.so.1 (libc6,x86-64) => {pilote}\n")
    liens = []
    monkeypatch.setattr(type(tmp_path), "symlink_to", lambda chemin, cible: liens.append((chemin,cible)))
    env = {}
    gpu.rendre_pilote_visible15(tmp_path, env)
    assert liens == [(tmp_path/"libcuda.so", pilote.resolve())]
    assert env["LIBRARY_PATH"] == str(tmp_path)
