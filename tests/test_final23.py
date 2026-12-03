"""Regressions measured in the first Phase 23 GPU campaign."""
import io
import json
from pathlib import Path

from PIL import Image

from agent.final23 import AgentPhase23Final, CadreFinal23, SuiviFinal23, quadrillage_final23
from agent.phase21 import lire21
from agent.phase22 import Client22, Scene22
from notebooks.generer_phase23 import code23


def faux(reponse):
    demandes = []

    def ouvrir(req, timeout):
        demandes.append(json.loads(req.data))
        return io.BytesIO(json.dumps({
            "choices":[{"message":{"content":reponse},"finish_reason":"stop"}],
        }).encode())

    return AgentPhase23Final(Client22(ouvrir=ouvrir)), demandes


def test_final23_cache_precedent_stable_et_clavier_seul():
    agent, appels = faux("tap ArrowLeft")
    agent.jeu_t = 0.
    image = Image.new("RGB",(800,500))
    agent._acteur22(image, {"controls":"Arrow keys","remaining_s":80}, 2., "", 1, False)
    agent._acteur22(image, {"controls":"Arrow keys","remaining_s":79}, 3., "", 1, False)
    avant, apres = (a["messages"] for a in appels)
    assert avant[0] == apres[0]
    assert avant[1]["content"][:2] == apres[1]["content"][:2]
    assert "click" not in avant[0]["content"].casefold()
    assert "Controls: Arrow keys" in avant[0]["content"]
    assert avant[1]["content"][-1] != apres[1]["content"][-1]


def test_final23_recuperation_locale_et_direction_reutilisable():
    agent, appels = faux("tap ArrowLeft")
    agent.jeu_t, agent.cle_vue, agent.dernier_t = 0., 1, 5.
    agent.directions = ["ArrowLeft","ArrowRight"]
    agent.scene = Scene22(delta=.001,bouge=False)
    ops = lire21("tap ArrowLeft")
    for t in (2.,3.,4.):
        agent.journal.append({"cle":1,"ops":ops,"prog":ops,"cmd":"tap ArrowLeft","mode":"acteur","change":.001,"t":t})
    image = Image.new("RGB",(800,500))
    assert agent._acteur22(image, {}, 5., "", 1, False) == "tap ArrowRight"
    assert "LOCAL BLOCK" in appels[-1]["messages"][1]["content"][-1]["text"]
    assert not agent.memoire.morts_ici(1)
    agent.scene = Scene22(delta=.02,bouge=True)
    assert agent._acteur22(image, {}, 6., "", 1, False) == "tap ArrowLeft"
    assert "LOCAL BLOCK" not in appels[-1]["messages"][1]["content"][-1]["text"]


def test_final23_direction_inverse_repetee_et_rejet_signal_rare():
    suivi = SuiviFinal23()
    suivi.avatar = {"pas":{("ArrowRight",):[(-.1,0.)]*6,():[(0.,0.)]*8}}
    assert suivi.controles() == "ArrowRight->left"
    suivi.sens_tour.clear()
    suivi.avatar["pas"][("ArrowRight",)] = [(-.1,0.)]*2 + [(0.,0.)]*5
    assert not suivi.controles()


def test_final23_vue_compacte_et_grille_memoisee():
    agent, _ = faux("tap ArrowRight")
    agent.jeu_t = 0.
    agent.avec_souris = True
    image = Image.new("RGB",(1536,960),(80,90,100))
    data = io.BytesIO()
    image.save(data, format="JPEG")
    agent.images.append((2.,data.getvalue()))
    agent.latences_acteur22.append(330.)
    agent.scene = Scene22(bouge=True,camera=True)
    vues,_ = agent._vues23(image, {}, 2.5, True)
    assert [max(x.size) for x in vues] == [256,768]
    assert quadrillage_final23(vues[-1].size) is quadrillage_final23(vues[-1].size)
    assert vues[-1].getpixel((77,100)) != image.getpixel((77,100))
    agent.latences_acteur22.extend([341.]*6)
    assert len(agent._vues23(image, {}, 2.5, True)[0]) == 1


def test_final23_cadre_union_plein_optimise():
    cadre = CadreFinal23()
    vue = Image.new("RGB",(800,500),"black")
    vue.paste("white",(18,18,782,482))
    cadre.voir(vue, 800,500)
    assert cadre.taille_pleine == vue.size
    cadre.voir(Image.new("RGB",vue.size),800,500)
    assert cadre.image is None and cadre.ecran is None


def test_final23_coach_ne_transformepas_mouvement_en_menu():
    agent, _ = faux("tap ArrowRight")
    agent.jeu_t, agent.preuve_jeu_t22 = 0., 9.5
    agent.scene = Scene22(bouge=True,delta=.03)
    agent._noter22("STATE: menu\nPLAN: Inspect the next choice", 10., 9., 1)
    assert agent.etat_coach != "menu"
    agent.scene = Scene22(bouge=False,delta=.001)
    agent._noter22("STATE: menu\nPLAN: Inspect the next choice", 15., 14., 1)
    assert agent.etat_coach == "menu"


def test_final23_isolement_et_anti_overfitting():
    from evaluation.banc_elargi22 import JEUX_INEDITS22

    source = Path("agent/final23.py").read_text(encoding="utf-8").casefold()
    assert all(jeu not in source for jeu in (*JEUX_INEDITS22,"asteroid_capitalist","blarglike","cavebots","off_line"))
    assert "class Agent(AgentPhase23Final)" in code23(final=True)
    assert "class Agent(AgentPhase23):" in code23()
