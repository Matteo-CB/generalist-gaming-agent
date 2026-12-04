from collections import Counter
from io import BytesIO
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import json

import numpy as np
from PIL import Image, ImageDraw
import pytest

from agent.memoire25 import CarteSalles25, Memoire25, champs25, reponse_finale25
from agent.perception25 import ControleurAxes25, Mouvement25, Perception25, Scene25, image25
from agent.phase25 import AgentPhase25, Client25, commandes25, suite_taps25
from notebooks.generer_phase25 import code25


def sprite(x, y, *, hud=None):
    im = Image.new("RGB", (1600, 1000), (12, 15, 20))
    dessin = ImageDraw.Draw(im)
    dessin.rectangle((x, y, x+27, y+27), fill=(240, 200, 200))
    if hud is not None:
        dessin.rectangle((155, 25, 182, 52), fill=hud)
    return im


def observation(t, im=None, *, left=0., keys=()):
    out = BytesIO()
    (im or sprite(600,400)).save(out,"PNG")
    return SimpleNamespace(image=out.getvalue(),elapsed_s=t,program_left_s=left,held={"keys":keys},
                           last_action={"ok":True},info={"width":1600,"height":1000,
                           "controls":"Move with ArrowLeft / ArrowRight. Enter starts."})


def test_petit_sprite_et_hud_seul():
    perception=Perception25()
    perception.voir(sprite(600,400))
    scene=perception.voir(sprite(625,400))
    assert 1 <= scene.playfield_cells <= 16
    assert scene.effet().startswith("LOCAL MOVE")
    assert scene.isole and scene.isole.vecteur[0]>0
    for rgb in [(220,220,220),(190,190,190),(240,240,240)]:
        scene=perception.voir(sprite(625,400,hud=rgb),repos=True)
    assert scene.hud_cells and not scene.playfield_cells
    assert scene.effet() == "HUD ONLY (player stayed in place)"


@pytest.mark.parametrize("bon_sens", [(-1,0),(0,1)])
def test_axes_reciproques_et_preuve_isolee(bon_sens):
    axes=ControleurAxes25()
    px,py=.5,.5
    sens=bon_sens
    for i in range(8):
        signe=1 if i%2==0 else -1
        qx,qy=px+signe*sens[0]*.02,py+signe*sens[1]*.02
        scene=Scene25(3,mouvements=(Mouvement25((px,py),(qx,qy)),),connue=True)
        axes.voir(i+.2,"ArrowRight" if signe==1 else "ArrowLeft",scene)
        px,py=qx,qy
        if i<7:
            assert not axes.texte(i+.2)
    assert ("INVERTED" if sens[0] else "REMAPPED") in axes.texte(8.)
    for kwargs in ({"autonome":True},{"gravite":True},{"score_monte":True},{"repos":True}):
        axes.voir(9.,"ArrowRight",scene,**kwargs)
        assert not axes.texte(9.)
    axes.voir(10.,"ArrowRight",Scene25(8,camera=True,mouvements=scene.mouvements,connue=True))
    assert not axes.texte(10.)
    axes.voir(12.,"ArrowRight",Scene25(8,mouvements=scene.mouvements*2,connue=True))
    assert not axes.texte(12.)


def test_camera_translation():
    rng=np.random.default_rng(42)
    a=np.repeat(rng.integers(10,245,(200,320,1),dtype=np.uint8),3,axis=-1)
    p=Perception25()
    p.voir(Image.fromarray(a))
    assert p.voir(Image.fromarray(np.roll(a,12,axis=1))).camera


@pytest.mark.parametrize("etat", ["menu","over","playing"])
def test_clic_valide_pas_remplace_par_wait(etat):
    a=AgentPhase25()
    a.avec_souris=True
    a.etat=etat
    a.menu_echecs=Counter({(500,500):2})
    ops=commandes25("click 500 500",True)
    resultats=[a._envoyer(ops,observation(1.),sprite(600,400),1.,"actor") for _ in range(30)]
    assert all(r.tool=="click" for r in resultats)
    assert (len({str(r.params) for r in resultats})>1)==(etat!="playing")


def test_hold_naturel_et_pre_lancement_avant_fin():
    class Modele:
        debute=Event()
        finir=Event()

        def demander(self,*args,**kwargs):
            self.debute.set()
            assert self.finir.wait(2.)
            return "hold ArrowRight",False

    modele=Modele()
    a=AgentPhase25(modele)
    a.dernier_t=0.
    a.etat="playing"
    a.fixe="CONTROLS: ArrowRight"
    ops=commandes25("hold ArrowRight+Space 800",False)
    action=a._envoyer(ops,observation(.2),sprite(600,400),.2,"actor")
    assert action.params["steps"][0]["duration_frames"]==16
    action=a.step(observation(.6,left=.56,keys=("ArrowRight","Space")),[])
    assert action.tool=="skip" and modele.debute.wait(2.)
    assert a.causes_episode["pipelined"]==1
    modele.finir.set()
    a.job25.fil.join(2.)
    action=a.step(observation(.8,left=.2,keys=("ArrowRight","Space")),[])
    assert action.tool=="sequence"
    assert action.params["steps"][0]["duration_frames"]>=13


def test_route_parse_sans_echo_et_mur_apres_observation():
    texte=reponse_finale25({"content":"<think>ROUTE: tap x</think>\nPLAN: tap y\nROUTE: tap ArrowLeft; tap ArrowUp; tap ArrowRight"})
    ops=commandes25(texte,False,route=True)
    assert len(ops)==3
    assert not commandes25("PLAN: tap ArrowUp",False)
    assert not commandes25("ROUTE: hold ArrowUp 800",False,route=True)
    a=AgentPhase25()
    a.etat="playing"
    a.route.charger(ops)
    a.route.prochain(2.)
    a.derniere_entree={"scene":Scene25(connue=True)}
    assert a._observer_route(2.2,False,False)
    assert not a._observer_route(2.4,False,False)
    assert not a.route.file
    assert ((0,0),"ArrowLeft") in a.grille.murs


def test_route_declenchee_au_repos_et_pas_executer_si_reprise_mouvement():
    class Modele:
        def demander(self,msg,role,t,**kwargs):
            assert role=="route"
            return "ROUTE: tap ArrowLeft; tap ArrowUp; tap ArrowRight",False
    a=AgentPhase25(Modele())
    a.dernier_t=2.
    a.etat="playing"
    a.t_envoi=2.
    a.t_mouvement_discret=1.8
    a.dernier_ops=commandes25("tap ArrowLeft",False)
    a.perception.voir(sprite(600,400))
    for t in (2.4,2.6):
        assert a.step(observation(t),[]).tool=="skip"
    assert a.job25.fil is not None
    a.job25.fil.join(2.)
    assert a.step(observation(2.8),[]).tool=="press_key"
    a.autonome_jusque=4.
    a.scene=Scene25(250,connue=True)
    a._observer_route(3.2,False,False)
    assert not a.route.file


def test_stratege_texte_entier_et_score_lu_uniquement_du_hud():
    plan="Take the open corridor. Follow the corner until the workbench becomes reachable. Collect any missing tools. Use the visible interaction control while standing by the bench."
    m=Memoire25()
    m.integrer(champs25("SCORING: how points actually increase\nHUD: SCORING: items score\nPLAN: "+plan+"\nSTATE: playing"),1.)
    assert m.score is None and "SCORING" not in m.champs
    assert len(plan)>140 and plan in m.playbook()
    m.integrer(champs25("HUD: score=18; inventory 6 of 8"),2.)
    assert m.score==18 and len(m.playbook())<=950


def test_client_budget_raisonnement_et_pas_de_contrainte_json():
    corps=[]
    def ouvrir(req,timeout):
        corps.append(json.loads(req.data))
        return BytesIO(b'{"choices":[{"message":{"content":"<think>hidden</think>ROUTE: tap ArrowUp"}}]}')
    c=Client25(ouvrir=ouvrir)
    assert c.demander([],"route",2.) == ("ROUTE: tap ArrowUp",False)
    assert corps[0]["chat_template_kwargs"]["enable_thinking"]
    assert corps[0]["custom_params"]=={"thinking_budget":300}
    assert corps[0]["max_tokens"]==460 and "response_format" not in corps[0]
    c.demander([],"actor",3.)
    assert not corps[1]["chat_template_kwargs"]["enable_thinking"]


def test_prefix_vues_et_cartes_bornes_en_600s():
    a=AgentPhase25()
    vue=sprite(600,400)
    a._configurer({"controls":"Mouse and WASD","description":"Move to the exit"},vue)
    a.etat="playing"
    a.autonome_jusque=610.
    a.images.append((.6,vue))
    a.images.append((.8,vue))
    m1,dt=a._messages(vue,1.05,"actor")
    m2,_=a._messages(vue,1.2,"actor")
    assert dt==pytest.approx(.45)
    assert m1[0]==m2[0] and m1[1]["content"][0]==m2[1]["content"][0]
    assert len(m1[1]["content"])==4
    a.latences.append(370)
    _,dt=a._messages(vue,1.2,"actor")
    assert dt is None
    assert image25(vue,768,souris=False).tobytes()!=image25(vue,768,souris=True).tobytes()
    carte=CarteSalles25()
    carte.enregistrer(Image.new("L",(160,100),0),None,0)
    carte.enregistrer(Image.new("L",(160,100),255),"ArrowRight",2)
    carte.enregistrer(Image.new("L",(160,100),0),"ArrowLeft",3)
    assert "RIGHT->R2" in carte.texte()
    for t in range(600):
        a.grille.observer("d",Scene25(4,mouvements=(Mouvement25((.5,.5),(.52,.5)),),connue=True))
        a.grille.observer("ArrowDown",Scene25(connue=True))
        a.vues_coach.append((t,vue))
        a.images.append((t,vue))
    assert len(a.grille.visites)<=256 and len(a.grille.murs)<=256
    assert len(a.images)==12 and len(a.vues_coach)==24


def test_agent_embarque_sans_noms_de_jeux():
    noms=("asteroid_capitalist","blarglike","cavebots","off_line","esquive20","donjon20","caisses20","menus20",
          "tir20","inverse20","plateforme22","salles22","atelier22","colonie20")
    racine=Path(__file__).resolve().parents[1]
    for nom in ("phase25","perception25","memoire25"):
        source=(racine/"agent"/(nom+".py")).read_text(encoding="utf-8").lower()
        assert all(jeu not in source for jeu in noms)
    assert "mode_reflechi25=False" in code25(mode_reflechi=False)
    assert "mode_reflechi25=True" in code25()


def test_route_pas_declenchee_apres_camera_ou_maintien_continu():
    def rester_brut(role_jour):
        class Modele:
            def demander(self,msg,role,t,**kwargs):
                role_jour.append(role)
                return "hold ArrowRight",False
        return Modele()
    roles=[]
    a=AgentPhase25(rester_brut(roles))
    a.dernier_t=2.
    a.etat="playing"
    a.t_envoi=2.
    a.t_mouvement_discret=1.8
    a.continu_jusque=14.
    a.repos_n=2
    a.perception.voir(sprite(600,400))
    a.step(observation(2.6),[])
    a.job25.fil.join(2.)
    assert roles==["actor"]


def test_reponse_coupee_garde_uniquement_operations_entieres():
    ops=commandes25("hold ArrowRight 800; tap Spac",False,coupe=True)
    assert len(ops)==1 and ops[0].ms==800
    assert not commandes25("hold ArrowRight 8",False,coupe=True)
    assert not commandes25("ROUTE: tap ArrowRight; tap ArrowLeft",False,coupe=True,route=True)
    assert len(commandes25("ROUTE: ArrowRight; ArrowLeft",False,route=True))==2

def test_suite_de_taps_classable_sans_etiqueter_maintien_mixte():
    assert suite_taps25(commandes25("tap ArrowDown; tap ArrowDown; tap ArrowRight",False))
    assert not suite_taps25(commandes25("hold ArrowRight 400; tap ArrowUp",False))
    assert not suite_taps25(commandes25("tap Space",False))
    a=AgentPhase25()
    a.dernier_t=2.
    a.etat="playing"
    a._envoyer(commandes25("tap ArrowRight; tap ArrowRight; tap ArrowUp",False),
               observation(2.),sprite(610,400),2.,"actor")
    a.perception.voir(sprite(610,400))
    a._percevoir(observation(2.4,sprite(635,400)),sprite(635,400),2.4)
    assert a.t_mouvement_discret==2.4

def test_attente_finale_predite_sans_couper_le_dernier_maintien():
    a=AgentPhase25()
    a.etat="playing"
    a.camera_jusque=10.
    a.dernier_ops=commandes25("hold ArrowRight 800; wait 1000",False)
    obs=observation(.2)
    obs.frame=4
    obs.program=[{"keys":["ArrowRight"],"end_frame":16},{"keys":[],"end_frame":36}]
    assert a._reste_utile(obs,1.6,.2)==pytest.approx(.6)
    obs.frame=16
    assert a._reste_utile(obs,1.,.8)==0
    a.dernier_ops=commandes25("wait 1000",False)
    assert a._reste_utile(obs,1.,.8)==1.


def test_tap_terminal_conserve_le_maintien_ouvert():
    a=AgentPhase25()
    a.etat="playing"
    a.camera_jusque=10.
    ops=commandes25("hold ArrowRight; tap Space",False)
    action=a._envoyer(ops,observation(.2),sprite(610,400),.2,"actor")
    etapes=action.params["steps"]
    assert ["ArrowRight","Space"] in [e["keys"] for e in etapes]
    assert etapes[-2]["keys"]==["ArrowRight"] and etapes[-2]["duration_frames"]>=13
    recu=a._envoyer(commandes25("hold ArrowRight 800; tap Space",False),
                   observation(.4),sprite(610,400),.4,"actor")
    assert recu.params["steps"][0]["duration_frames"]==16
    assert a.maintien_actif is None

def test_continuite_du_tap_entre_maintien_identique_sans_reduire_les_durees():
    a=AgentPhase25()
    a.etat="playing"
    a.camera_jusque=10.
    ops=commandes25("hold ArrowRight 150; tap Space; hold ArrowRight 200",False)
    action=a._envoyer(ops,observation(.2),sprite(610,400),.2,"actor")
    etapes=action.params["steps"]
    assert [s["duration_frames"] for s in etapes[:3]]==[3,2,4]
    assert [s["keys"] for s in etapes[:3]]==[["ArrowRight"],["ArrowRight","Space"],["ArrowRight"]]
    assert etapes[-2]["keys"]==["ArrowRight"] and etapes[-2]["duration_frames"]>=13
    assert a.maintien_actif.touches==("ArrowRight",)
    autre=commandes25("hold ArrowLeft 150; tap Space; hold ArrowRight 200",False)
    action=a._envoyer(autre,observation(.4),sprite(610,400),.4,"actor")
    assert ["ArrowRight","Space"] not in [s["keys"] for s in action.params["steps"]]
    assert a.maintien_actif is None


def test_boucle_stable_avertit_sans_inventer_effet_ni_modifier_action():
    a=AgentPhase25()
    a.etat="playing"
    a.epoque=9
    for _ in range(5):
        a.journal.append({"epoque":9,"cmd":"tap ArrowRight","scene":Scene25(connue=True)})
    assert "did not change" in a._boucle25(9.)
    ops=commandes25("tap ArrowLeft",False)
    recu=a._envoyer(ops,observation(9.),sprite(610,400),9.,"actor")
    assert recu.tool=="press_key" and recu.params["key"]=="ArrowLeft"
    a.epoque+=1
    assert a._boucle25(10.)==""
    for _ in range(5):
        a.journal.append({"epoque":10,"cmd":"hold w 200; hold a 200","scene":Scene25(100,connue=True)})
    assert a._boucle25(30.)==""
    a.memoire.score=0.
    assert "has not advanced" in a._boucle25(30.)
    a.memoire.gain_t=29.
    assert not a._boucle25(30.)


def test_coach_priorise_preuve_et_test_joue_une_fois():
    from agent.phase25 import STRATEGE25, signature_essai25

    a=AgentPhase25()
    a.etat="playing"
    vue=sprite(610,400)
    essai="tap ArrowRight => see whether player moves"
    texte="STATE: playing\nHUD: score=0\nPHASE: Reach open space.\nPLAN: Inspect the next tile.\nTEST: "+essai
    assert "STATE, HUD, PHASE, PLAN" in STRATEGE25
    def reponse():
        a.coach.lancer((a.index_partie,a.epoque,1.,"coach"),lambda: (texte,False))
        a.coach.fil.join(1.)
        a._traiter_coach(vue,2.)
    reponse()
    assert a.memoire.champs["TEST"]==essai
    ops=commandes25("tap ArrowRight",False)
    a._envoyer(ops,observation(2.),vue,2.,"actor")
    assert a.tests_tentes[-1]==signature_essai25(ops)
    assert a.causes_episode["tests_joues"]==1 and "TEST" not in a.memoire.champs
    reponse()
    assert "TEST" not in a.memoire.champs


def test_observation_hud_affine_no_effect_sans_inventer_un_deplacement():
    a=AgentPhase25()
    a.etat="playing"
    a.t_envoi=1.
    a.derniere_entree={"scene":Scene25(connue=True)}
    class ObservationFixe:
        def voir(self,image,repos):
            return Scene25(0,2,connue=True)
    a.perception=ObservationFixe()
    vue=sprite(610,400)
    a._percevoir(observation(1.4),vue,1.4)
    assert a.derniere_entree["scene"].hud_cells==2
    assert a.derniere_entree["scene"].playfield_cells==0
