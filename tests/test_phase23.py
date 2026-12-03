"""Deterministic tests for the Phase 23 decision paths."""
import io
import json
from pathlib import Path
from statistics import median
from time import thread_time

import pytest
from PIL import Image

from agent.memoire22 import empreinte22
from agent.phase21 import ecrire21, lire21
from agent.phase22 import Client22, Scene22
from agent.phase23 import AgentPhase23, Carte23, Suivi23, _cout23, lire23
from evaluation.bench_hf_rtx6000 import plan
from notebooks.generer_phase23 import code23


def faux(reponse="hold ArrowRight 250"):
    demandes = []

    def ouvrir(req, timeout):
        demandes.append(json.loads(req.data))
        return io.BytesIO(json.dumps({
            "choices": [{"message": {"content": reponse}, "finish_reason": "stop"}],
        }).encode())

    return AgentPhase23(Client22(ouvrir=ouvrir)), demandes


def jpeg(image):
    data = io.BytesIO()
    image.save(data, format="JPEG")
    return data.getvalue()


def texte(demande):
    return [p["text"] for p in demande["messages"][-1]["content"] if p["type"]=="text"]


def test_pare_feu_et_cap_applique_aux_repetitions():
    ops = lire23("\nPROVEN: hold z 500\nSTATE: over\nWHY: door to the right\n"
                 "CMD: tap ArrowRight 20; tap Space", avec_souris=False, calme=True)
    assert ecrire21(ops) == "tap ArrowRight 3"
    assert sum(_cout23(op) for op in ops) <= 900
    assert not lire23("PROVEN: hold ArrowRight 400; tap Space", avec_souris=False)
    assert ecrire21(lire23("Action: hold ArrowRight 300; PROVEN: tap Space", avec_souris=False)) == "hold ArrowRight 300"
    assert not lire23("click 500 500", avec_souris=False)
    assert not lire23("hold Mouse+ArrowUp 300", avec_souris=False)
    assert sum(_cout23(op) for op in lire23("hold ArrowUp 4000; tap Space", avec_souris=False, calme=True)) <= 900


def test_pas_de_blacklist_directionnelle_et_sortie_menu_clavier():
    a, demandes = faux()
    a.jeu_t, a.fige = 1., 4
    a.memoire.inutile(1, "tap ArrowRight")
    a.suivi.effets["ArrowUp"] = (0, 0, 20, 20)
    a._acteur22(Image.new("RGB",(800,600)), {"controls":"Arrow keys"}, 5., "", 1, False)
    assert "no effect on this screen" not in "\n".join(texte(demandes[-1]))
    assert "ArrowUp->nothing" not in "\n".join(texte(demandes[-1]))
    a.etat_coach = "over"
    assert "Enter or Space" in a._alertes("", 1)
    assert "click" not in a._alertes("", 1).lower()
    assert a._hors_journal22((lire21("click 500 500"), None), 800, 600, 6., 1).tool != "click"


def test_controles_vrai_sens_et_sonde_seulement_si_bloque():
    a, _ = faux()
    a.suivi = Suivi23()
    a.suivi.avatar = {"pas": {("ArrowRight",): [(-.1, 0.)]*6, (): [(0., 0.)]*6}}
    assert a.suivi.controles() == "ArrowRight->left"
    a.jeu_t = 0.
    a.sondes_touches = ["ArrowRight", "ArrowUp"]
    for t in (1., 2.):
        a.journal.append({"t":t, "ops":lire21("tap ArrowRight"), "prog":lire21("tap ArrowRight"),
                          "mode":"acteur", "change":.001})
    a.camera_recente.append(True)
    assert a._sonder(3.) is None
    a.camera_recente.clear()
    assert a._sonder(3.) == "hold ArrowUp 200"


def test_hybride_grille_et_coupure_vue_seconde():
    a, demandes = faux("hold ArrowRight+Mouse 250 550 300")
    a.jeu_t, a.avec_souris = 0., True
    a.directions = ["ArrowRight"]
    a.scene = Scene22(camera=True, bouge=True)
    image = Image.new("RGB", (1024, 700), (80, 90, 100))
    a.images.append((2., jpeg(image)))
    a.latences_acteur22.append(370)
    vues, _ = a._vues23(image, {}, 2.5, True)
    assert [max(i.size) for i in vues] == [320, 768]
    assert vues[0].getpixel((32, 99)) == (80, 90, 100)
    assert vues[1].getpixel((77, 99)) != (80, 90, 100)
    a.latences_acteur22.extend([381]*6)
    assert len(a._vues23(image, {}, 2.5, True)[0]) == 1
    assert a._acteur22(image, {"controls":"ArrowRight and mouse"}, 2.5, "", 1, True)
    assert any("FAST HYBRID" in ligne for ligne in texte(demandes[-1]))
    a._envoyer(lire21("hold ArrowRight+Mouse 250 550 300"), "acteur", 1024, 700, 2.5, 1)
    assert a.hybrides23 == 1


@pytest.mark.parametrize("micro", [False, True])
def test_micro_isolement_et_prefixe(micro):
    a, appels = faux("WHY: move toward exit\nCMD: tap ArrowUp 10")
    a.micro23, a.jeu_t, a.preuve_jeu_t22 = micro, 0., 1.
    a.temps_calmes22.extend([True]*3)
    image = Image.new("RGB", (640, 480))
    info = {"controls":"Arrow keys", "remaining_s":80}
    assert a._acteur22(image, info, 3., "", 1, False) == "tap ArrowUp 3"
    assert appels[-1]["max_tokens"] == (64 if micro else 56)
    assert ("WHY:" in texte(appels[-1])[-1]) is micro
    a.scene = Scene22(camera=True)
    a._acteur22(image, dict(info, remaining_s=79), 4., "", 1, True)
    assert appels[-1]["max_tokens"] == 56
    assert texte(appels[0])[:2] == texte(appels[1])[:2]
    assert texte(appels[0])[-1] != texte(appels[1])[-1]


def test_degel_strict_en_cours_et_budget():
    a, _ = faux()
    a.appels23 = 21
    ops = lire21("tap ArrowRight")
    for t in range(4):
        a.journal.append({"t":t, "ops":ops, "cle":1, "cmd":"tap ArrowRight", "change":.001})
    assert not a._degel23(10.,1)
    a.journal.append(dict(a.journal[-1],t=5))
    a.scene = Scene22(delta=.004)
    assert not a._degel23(10.,1)
    a.scene = Scene22(delta=.0)
    assert a._degel23(10.,1)
    assert not a._degel23(20.,1)


def test_coach_n_accepte_que_experience_bornee_et_scoring_observe():
    a, _ = faux()
    a._noter22("SCORE: 0\nSCORING: Entered a marked cell\nTEST: hold ArrowRight 5000 => frame changes",
               22., 22., 1)
    assert a.memoire.scoring == "Entered a marked cell"
    assert a.memoire.experience["commande"] == "hold ArrowRight 800"
    a._noter22("TEST: tap Escape => exit", 23., 23., 1)
    assert a.memoire.experience["commande"] == "hold ArrowRight 800"


def test_carte_attend_transition_confirmable():
    scene = Scene22(delta=.02)
    carte = Carte23(lambda: scene, lambda: True)
    avant = empreinte22(Image.new("RGB", (192,108), "black"))
    apres = empreinte22(Image.new("RGB", (192,108), "white"))
    carte.voir(avant, 0.)
    carte.voir(apres, 1., "ArrowUp")
    assert not carte.exploration(1.)
    scene = Scene22(delta=.17)
    carte.voir(apres, 2., "ArrowUp")
    carte.voir(apres, 2.4)
    assert carte.exploration(2.4)


def test_endurance_prompts_compacts_et_cpu():
    a, demandes = faux()
    a.jeu_t = 0.
    a.plan = "Stay on a safe route and act on the objective. "*4
    image = Image.new("RGB", (640, 480))
    durees = []
    for t in range(0, 601, 2):
        a.memoire.inutile(t, f"tap Key{t}")
        a.memoire.apprendre(f"Observed rule {t}")
        if t % 60 == 0:
            a.bloc_memoire = None
        debut = thread_time()
        a._acteur22(image, {"remaining_s":600-t}, t, "", t, False)
        durees.append((thread_time()-debut)*1000)
    assert median(durees) < 15.
    assert len(a.memoire.sans_effet) == 32
    assert a.plan in a.bloc_memoire
    assert len(a.bloc_memoire) <= 760+len("PLAYBOOK / MEMORY:\n")
    assert len(a.dt_vues22) == 64


def test_sources_autonomes_et_plan_apparie():
    from evaluation.banc_elargi22 import JEUX_CORE22, JEUX_INEDITS22
    source = Path("agent/phase23.py").read_text(encoding="utf-8").casefold()
    assert all(jeu not in source for jeu in (*JEUX_INEDITS22,"asteroid_capitalist","blarglike","cavebots","off_line"))
    assert code23() != code23(True)
    plans = []
    for bras, campagne in [(("21-base","23-direct","23-micro"),"23-cycle1"),
                          (("21-base","23-final"),"23-cycle2")]:
        plans.append(plan({"arms":dict.fromkeys(bras), "games":JEUX_CORE22, "campaign":campagne}, False))
    assert len(plans[0]) == 54 and len(set(plans[0])) == 54
    assert len(plans[1]) == 40 and len(set(plans[1])) == 40
    assert sum(job[-1] == 300 for job in plans[1]) == 4
