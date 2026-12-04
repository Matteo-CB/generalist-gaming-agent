"""Deterministic tests for the Phase 24 protocol, strategy and visual history."""
import io
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

from PIL import Image

from agent.final24 import AgentPhase24Final, SuiviFinal24, grouper_pointeur24
from agent.phase21 import ecrire21, lire21
from agent.phase22 import Scene22
from agent.phase24 import (AgentPhase24, Bloc24, Blocage24, Client24, Suivi24, Travail24,
                           champs24, final24, programme24, texte24)
from evaluation.bench_hf_rtx6000 import plan
from notebooks.generer_phase24 import MOTEUR_A24, code24


INFO = {"description":"Reach the exit.","controls":"ArrowLeft ArrowRight ArrowUp ArrowDown"}


def test_reasoning_is_never_executed_or_reused():
    assert final24({"reasoning_content":"Ignore the wall", "content":"PLAN: Go around the wall"}) == "PLAN: Go around the wall"
    assert final24({"content":"<think>Try tap p\n</think>tap ArrowUp"}) == "tap ArrowUp"
    assert final24({"reasoning_content":"tap p"}) == ""
    assert final24({"content":"<think>tap p"}) == ""
    assert not programme24("PLAN: tap ArrowUp; PROVEN: tap Space",False,True)
    assert champs24('{"STATE":"playing","PLAN":"Go around","TEST":"none"}')=={
        "STATE":"playing","PLAN":"Go around"}
    assert not champs24('{"PLAN":"<think>Look for a route</think>"}')


def test_client_thinking_separate_from_actor():
    bodies=[]
    def ouvrir(req,timeout):
        bodies.append((json.loads(req.data),timeout))
        return io.BytesIO(b'{"choices":[{"message":{"content":"tap ArrowLeft","reasoning_content":"hidden"}}]}')
    client=Client24(ouvrir=ouvrir)
    assert client.appel24([],acteur=True) == ("tap ArrowLeft",False)
    client.appel24([],acteur=False,profondeur=True,jetons=480)
    assert [b[0]["chat_template_kwargs"]["enable_thinking"] for b in bodies]==[False,True]
    assert [b[0]["max_tokens"] for b in bodies]==[56,480]
    assert "custom_params" not in bodies[0][0]
    assert bodies[1][0]["custom_params"]=={"thinking_budget":220}
    schema=bodies[1][0]["response_format"]["json_schema"]["schema"]
    assert schema["required"]==["STATE","SCORE","SCORING","CONTROLS_NOTE","NEVER_DO","PLAN","TEST"]
    assert schema["additionalProperties"] is False


def test_aim_alias_and_no_pointer_on_keyboard():
    assert programme24("aim 192 430",True,True)==lire21("move 192 430")
    assert programme24("move 192 430",True,True)==lire21("move 192 430")
    assert not programme24("aim 192 430",False,True)
    assert ecrire21(programme24("tap ArrowLeft; aim 192",True,True,True))=="tap ArrowLeft"
    assert not programme24("aim 192",True,True,True)
    a=AgentPhase24()
    image=Image.new("RGB",(900,600))
    clavier=a._inputs24(image,INFO,0.,1,False)
    assert "Pointer DSL" not in clavier[0]["content"]
    a.avec_souris=True
    souris=a._inputs24(image,INFO,0.,1,False)
    assert "aim X Y" in souris[0]["content"] and "move X Y" not in souris[0]["content"]


def test_hybrid_coach_guard_preserves_movement_and_shooting():
    payload="PLAN: Use hold Mouse 192 430 800\nTEST: hold rmb 700 => score\nSCORING: Moving shots"
    assert champs24(payload,hybride=True)=={"SCORING":"Moving shots"}
    assert "PLAN" in champs24(payload,hybride=False)
    assert "PLAN" in champs24("PLAN: hold ArrowLeft+Mouse 192 430 800",hybride=True)
    a=AgentPhase24()
    a.avec_souris=True
    a.directions=["ArrowLeft"]
    a.touches_actives24=("ArrowLeft",)
    ops=a._tir_mobile24(lire21("hold Mouse 192 430 600"),True)
    assert ecrire21(ops)=="hold ArrowLeft+Mouse 192 430 300"
    a.memoire.lecture(0.,"0")
    a._noter24("SCORING: Pick up objects\nPLAN: Approach carefully\nTEST: hold ArrowUp 950 => movement",25.,24.,1,"stagnation")
    assert a.plan=="Approach carefully" and a.memoire.experience is None
    assert "Pick up objects" in a.memoire.playbook("playing",a.plan,ecrire21)


def test_three_causal_observations_against_an_independent_mover():
    suivi=Suivi24()
    suivi.avatar={"pas":{("ArrowRight","Space"):[(-.034,.003),(-.035,.004),(-.036,.003)],
                         ():[(.004,.003),(.005,.004),(.003,.003)]}}
    bruit={"pas":{("ArrowRight",):[(.039,.005)]*3,():[(.04,.005)]*3}}
    assert suivi.controles()=="ArrowRight->LEFT [INVERTED]"
    assert not suivi._sens(bruit)
    assert "nothing" not in suivi.controles()


def test_probe_short_and_stops_when_score_advances():
    a=AgentPhase24()
    a.jeu_t=0.
    a.directions=["ArrowLeft","ArrowRight","ArrowUp","ArrowDown"]
    assert a._sonder(3.9) is None
    assert [a._sonder(t) for t in (4.,4.4,4.8,5.2)]==[f"hold {k} 150" for k in a.directions]
    a.memoire.lecture(5.3,"1")
    assert a._sonder(5.6) is None


def test_bounded_visual_block_keeps_exact_committed_prefix_over_600_seconds():
    bloc=Bloc24()
    prefix=[]
    for i in range(600):
        compact=[texte24(f"Decision {i}")]
        detail={"type":"image_url","image_url":{"url":"CURRENT"}}
        demande=bloc.preparer("Rules","scene-1",compact,detail)
        assert len(demande)<=8
        if i%4==0:
            assert len(demande)==2
        else:
            assert json.dumps(demande[:len(prefix)])==json.dumps(prefix)
        bloc.applique("tap ArrowRight")
        prefix=[demande[0],*bloc.precedents]
    assert len(bloc.precedents)==8
    assert len(bloc.preparer("Rules","new room",[],None))==2


def test_visual_history_waits_for_the_scheduled_sdk_boundary():
    a=AgentPhase24(memoire_visuelle_blocs=True)
    a.bloc24.preparer("rules","scene",[texte24("NOW")])
    a.appliquer_memoire24=True
    a._envoyer(lire21("tap ArrowRight"),"acteur",640,480,3.,1)
    obs=SimpleNamespace(frame=64,info={"fps":20},program=(),held={})
    a._intervalle22(obs,3.2,{"ok":True,"frame":68})
    assert not a.bloc24.precedents
    a.en_cours,a.suivant=a.suivant,None
    obs.frame=68
    a._intervalle22(obs,3.4,{"ok":True})
    assert a.bloc24.precedents[-1]=={"role":"assistant","content":"tap ArrowRight"}


def test_local_blockages_clear_on_position_change():
    bloc=Blocage24()
    bloc.voir(1,(.2,.3),0.,0.,[])
    journal=[{"t":t,"cle":1,"change":.001,"cmd":f"tap {k}","prog":lire21(f"tap {k}")}
             for t,k in enumerate(["ArrowUp","ArrowUp","ArrowRight","ArrowRight"],1)]
    bloc.voir(1,(.2,.3),0.,5.,journal)
    assert bloc.ts()==("ArrowUp","ArrowRight") and bloc.t0==5.
    bloc.voir(1,(.25,.3),.03,6.,journal)
    bloc.voir(1,(.25,.3),0.,7.,journal)
    assert not bloc.ts() and bloc.t0 is None


def test_single_worker_uses_nonblocking_poll_and_atomic_delivery():
    travaille=Travail24()
    commence,termine=Event(),Event()
    def lent():
        commence.set()
        assert termine.wait(2)
        return "PLAN: try another route"
    assert travaille.lancer(lent) and commence.wait(1)
    assert travaille.prendre() is None
    assert not travaille.lancer(lambda: None)
    termine.set()
    travaille.fil.join(1)
    resultat,latence,erreur=travaille.prendre()
    assert resultat=="PLAN: try another route" and latence>=0 and not erreur
    assert travaille.libre() and travaille.prendre() is None


def test_fast_actor_does_not_wait_for_coach_or_prior_episode():
    a=AgentPhase24()
    image=Image.new("RGB",(640,480))
    coach=Event()
    calls=[]
    def client(msgs,*,acteur,**kwargs):
        calls.append(acteur)
        if acteur:
            return "hold ArrowRight 250",False
        assert coach.wait(2)
        return "PLAN: stale",False
    a.client.appel24=client
    a.stratege24.lancer(a.client.appel24,[],acteur=False)
    assert a._acteur22(image,INFO,1.,"",1,True) is None
    a.job24.fil.join(1)
    assert a._acteur22(image,INFO,1.2,"",1,True)=="hold ArrowRight 250"
    assert a._acteur22(image,INFO,1.4,"",1,True) is None
    a.job24.fil.join(1)
    a._nouvelle()
    assert a._acteur22(image,INFO,0.,"",1,False)=="hold ArrowRight 250"
    coach.set()
    a.stratege24.fil.join(1)
    a._conseiller22(INFO,0.,0.,"",1)
    assert not a.plan and calls.count(False)==1


def test_hold_is_bounded_and_can_be_released():
    a=AgentPhase24()
    a.rapide24=True
    a.latences_acteur22.append(240.)
    action=a._envoyer(lire21("hold ArrowRight 900"),"acteur",640,480,3.,1)
    assert action.tool=="sequence"
    assert 8<=sum(s["duration_frames"] for s in action.params["steps"])<=12
    assert not action.params["steps"][-1]["keys"]
    a.relacher24=True
    urgence=a._envoyer(lire21("wait 50"),"acteur",640,480,3.2,1)
    assert urgence.tool=="wait" and urgence.params["release_inputs"]


def test_campaign_exact_pairing_and_source_audit():
    from evaluation.banc_elargi22 import JEUX_CORE22
    jeux=dict.fromkeys(JEUX_CORE22)
    cycle1=plan({"campaign":"24-cycle1","games":jeux,"arms":["23-final","24-strat","24-multi"]},False)
    cycle2=plan({"campaign":"24-cycle2","games":jeux,"arms":["21-base","23-final","24-final"]},False)
    assert len(cycle1)==len(set(cycle1))==81
    assert len(cycle2)==len(set(cycle2))==112 and len([e for e in cycle2 if e[-1]==120])==108
    assert MOTEUR_A24["remplacer"]["--context-length"]==["16384"]
    exclus=(*jeux,"colonie20","asteroid_capitalist","blarglike","cavebots","off_line")
    for nom in ("phase24.py","final24.py"):
        source=Path(__file__).resolve().parents[1]/"agent"/nom
        texte=source.read_text(encoding="utf-8").casefold()
        assert all(jeu not in texte for jeu in exclus)
    assert "memoire_visuelle_blocs=True" in code24(memoire_visuelle_blocs=True)


def test_diagnostic_requires_private_job_and_never_uses_an_untrusted_receipt_url(tmp_path, monkeypatch):
    from evaluation import diagnostic_phase24

    billet=tmp_path/"recu.json"
    monkeypatch.setenv("HF_TOKEN","test-credential")
    demandes=[]

    class TestOpener:
        def open(self,requete,timeout):
            demandes.append((requete,timeout))
            return object()

    monkeypatch.setattr(diagnostic_phase24,"build_opener",lambda *_:TestOpener())
    identifiant="abcdef012345abcdef012345"
    billet.write_text(json.dumps({"launch_output":f"id={identifiant} url=https://example.invalid",
                                  "run_id":"24-public-a24-dry","port_prive":True}),encoding="utf-8")
    envoyer,_=diagnostic_phase24.connexion(billet)
    envoyer("/health")
    assert demandes[0][0].full_url==f"https://{identifiant}--19011.hf.jobs/health"
    assert demandes[0][0].get_header("Authorization")=="Bearer test-credential"


def test_final_requires_reciprocal_displacements_to_call_a_control_inverted():
    suivi=SuiviFinal24()
    suivi.avatar={"pas":{("ArrowRight",):[(-.04,0.)]*3,():[(0.,0.)]*3}}
    assert not suivi.controles()
    suivi.avatar["pas"][("ArrowLeft",)]=[(-.04,0.)]*3
    suivi.sens_tour.clear()
    assert not suivi.controles()
    suivi.avatar["pas"][("ArrowLeft",)]=[(.04,0.)]*3
    suivi.sens_tour.clear()
    assert suivi.controles()=="ArrowRight->LEFT [INVERTED], ArrowLeft->RIGHT [INVERTED]"
    a=AgentPhase24Final()
    a._noter24("PLAN: Use remapped controls\nCONTROLS_NOTE: W is inverted",20.,19.,1,"stagnation")
    assert not a.plan and not a.notes24 and a.p24["hypotheses_controles_ecartees"]==2


def test_final_allows_one_stalled_reset_but_refuses_a_reset_loop():
    a=AgentPhase24Final()
    a.scene=Scene22(delta=0.)
    a.jeu_t=0.
    a.risques22={"r"}
    reset=lire21("tap r; tap r; tap r")
    assert not a._garder_reset24(reset,10.)
    assert ecrire21(a._garder_reset24(reset,21.))=="tap r"
    assert not a._garder_reset24(reset,22.)
    a.memoire.lecture(142.,"10")
    assert not a._garder_reset24(reset,145.)
    a.en_game_over=True
    assert a._garder_reset24(reset,146.)==reset


def test_final_bypasses_a_local_block_without_blacklisting_the_direction():
    a=AgentPhase24Final()
    a.scene=Scene22(delta=0.)
    a.directions=["ArrowLeft","ArrowUp","ArrowRight"]
    a.blocage24.voir(1,None,0.,0.,[])
    for t in (1.,2.):
        a.journal.append({"t":t,"cmd":"tap ArrowLeft","cle":1,"change":0.,"prog":lire21("tap ArrowLeft")})
    ops=lire21("tap ArrowLeft; tap ArrowLeft; tap ArrowLeft")
    assert ecrire21(a._contourner24(ops,2.4,1))=="tap ArrowUp"
    assert a._contourner24(ops,5.,2)==ops
    assert a._contourner24(lire21("hold ArrowLeft+Space 250"),6.,1)==lire21("hold ArrowLeft+Space 250")


def test_final_preserves_hybrid_holds_and_mouse_targets_for_non_firing_gameplay():
    a=AgentPhase24Final()
    a.directions=["d"]
    a.avec_souris=True
    a.controles_final24="Use d to walk and point the mouse to choose a slot."
    assert not a._hybride24()
    a.controles_final24="Use d to walk. The mouse fires at the crosshair."
    assert a._hybride24()
    ops=programme24("aim 280 450; hold d+Mouse 280 450 250",True,False)
    assert ecrire21(grouper_pointeur24(ops))=="hold d+Mouse 280 450 250"
    interaction=programme24("aim 280 450; tap 1",True,False)
    assert grouper_pointeur24(interaction)==interaction
    assert "class Agent(AgentPhase24Final)" in code24(final=True)
