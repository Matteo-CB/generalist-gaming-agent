"""Phase 29, stage 1: the calibration of the engine (what the player's request costs, shape by shape)."""
import json
import tarfile
import threading
from types import SimpleNamespace

import pytest

from evaluation.calibration29 import (APPELS29, CHARGES29, FORMES29, PRIORITE_ACTEUR29, PRIORITE_COACH29, VARIANTES29,
                                      arguments29, calibrer29, cellule29, requete_acteur29, requete_coach29, resume29,
                                      textes29)

TEXTES = textes29("INSTRUCTIONS OF THE PLAYER", "INSTRUCTIONS OF THE COACH", "(tap a|tap b)", "(tap a)")


def test_arguments_du_moteur_sous_chaque_reglage():
    base = ["sglang", "serve", "--chunked-prefill-size", "8192", "--schedule-policy", "lpm"]
    assert arguments29(base, (), {}) == base and arguments29(base, (), {}) is not base
    assert arguments29(base, ("--enable-priority-scheduling",), {"--chunked-prefill-size": "256"}) == [
        "sglang", "serve", "--chunked-prefill-size", "256", "--schedule-policy", "lpm", "--enable-priority-scheduling"]
    with pytest.raises(ValueError):
        arguments29(base, (), {"--no-such-argument": "1"})
    noms = [nom for nom, *_ in VARIANTES29]
    assert noms[0] == "base" and len(set(noms)) == len(noms) and VARIANTES29[0][1:] == ((), {})   # the engine as it is, first


def test_formes_de_la_requete_du_joueur():
    from agent.phase21 import COTE21
    from agent.phase27 import VUE_AVANT27

    assert FORMES29["a27"] == ((VUE_AVANT27, COTE21), False, False)           # the request of Phase 27, at its own sizes
    reference = requete_acteur29(TEXTES, "a27", 3)
    contenu = reference["messages"][-1]["content"]
    assert [p["type"] for p in contenu] == ["image_url", "image_url", "text"] and reference["stop"] == ["\n"]
    assert reference["messages"][0]["content"] == TEXTES["acteur"] and "regex" not in reference and "priority" not in reference
    assert contenu[-1]["text"].startswith("Brief: ") and contenu[-1]["text"].endswith("Your commands:")
    assert reference["chat_template_kwargs"] == {"enable_thinking": False} and reference["max_tokens"] == 96
    une = requete_acteur29(TEXTES, "une-1024", 3)
    assert [p["type"] for p in une["messages"][-1]["content"]] == ["image_url", "text"]
    assert une["messages"][-1]["content"][-1] == contenu[-1]                  # the same text, one picture less
    assert une["messages"][-1]["content"][0] == contenu[1]                    # and the same picture of NOW
    assert requete_acteur29(TEXTES, "une-1024", 4)["messages"][-1]["content"][0] != une["messages"][-1]["content"][0]
    petite = requete_acteur29(TEXTES, "une-640", 3)["messages"][-1]["content"][0]["image_url"]["url"]
    assert len(petite) < len(une["messages"][-1]["content"][0]["image_url"]["url"])
    systeme = requete_acteur29(TEXTES, "systeme-640-grammaire", 3, PRIORITE_ACTEUR29)
    tete = systeme["messages"][0]["content"]
    assert tete == TEXTES["acteur"]+"\n\nTHIS GAME:\n"+TEXTES["stable"] and systeme["regex"] == TEXTES["regex"]
    assert systeme["priority"] == PRIORITE_ACTEUR29 and systeme["messages"][-1]["content"][-1]["text"].startswith("Game time: ")
    assert requete_acteur29(TEXTES, "systeme-1024", 9)["messages"][0]["content"] == tete      # the same head at every call
    coach = requete_coach29(TEXTES, 2, PRIORITE_COACH29)
    assert [p["type"] for p in coach["messages"][-1]["content"]] == ["image_url"]*3+["text"]
    assert coach["chat_template_kwargs"]["reasoning_effort"] == "medium" and coach["priority"] == PRIORITE_COACH29
    lourd = requete_coach29(TEXTES, 2, lourd=True)["messages"][-1]["content"]
    assert [p["type"] for p in lourd] == ["text"]+["image_url"]*3+["text"] and len(lourd[0]["text"].split()) > 5000
    assert requete_coach29(TEXTES, 3, lourd=True)["messages"][-1]["content"][0]["text"][:40] != lourd[0]["text"][:40]
    assert CHARGES29 == ("seul", "coach", "lourd", "relit") and APPELS29 >= 20
    assert all(len(forme) == 3 for forme in FORMES29.values())
    assert requete_acteur29(TEXTES, "systeme-768-deux", 3)["regex"] == TEXTES["regex_court"]      # two commands at most
    relit = requete_coach29(TEXTES, 2, relit=True)
    assert relit["max_tokens"] <= 32 and relit["chat_template_kwargs"]["enable_thinking"] is False
    assert relit["messages"][-1]["content"][0]["text"] == lourd[0]["text"]                       # all reading, as long


class FauxMoteur29:
    """An engine that answers at once: every body it was sent, the cached tokens it would report."""

    def __init__(self):
        self.corps, self.verrou = [], threading.Lock()

    def __call__(self, requete, timeout):
        if requete.data is None:                             # the health check of a restart
            return SimpleNamespace(status=200)
        corps = json.loads(requete.data)
        with self.verrou:
            self.corps.append(corps)
        if corps["messages"][0]["content"] == "BROKEN":
            raise OSError("refused")
        sortie = {"choices": [{"message": {"content": "tap a"}, "finish_reason": "stop"}],
                  "usage": {"prompt_tokens": 1500, "completion_tokens": 3,
                            "prompt_tokens_details": {"cached_tokens": 768, "image_tokens": 500}}}
        return SimpleNamespace(read=lambda: json.dumps(sortie).encode(), status=200)


class Reponse29:
    def __init__(self, faux, requete, timeout):
        self.r = faux(requete, timeout)

    def __enter__(self):
        return self.r

    def __exit__(self, *_):
        return False


def test_cellule_mesuree_seule_puis_a_cote_d_une_requete_de_coach():
    faux = FauxMoteur29()
    ouvrir = lambda requete, timeout: Reponse29(faux, requete, timeout)
    seule = cellule29(ouvrir, TEXTES, "systeme-640", "seul", (None, None))
    assert len(seule["appels"]) == APPELS29 and seule["coach"] == [] and seule["charge"] == "seul"
    assert all(c["max_tokens"] == 96 for c in faux.corps)
    bilan = resume29(seule)
    assert bilan["n"] == APPELS29 and bilan["cache"] == 768 and bilan["sortie"] == 3. and bilan["erreurs"] == 0
    assert bilan["p50"] <= bilan["p90"]
    chargee = cellule29(ouvrir, TEXTES, "une-640", "lourd", (PRIORITE_ACTEUR29, PRIORITE_COACH29))
    assert len(chargee["appels"]) == APPELS29 and len(chargee["coach"]) >= 1 and chargee["charge"] == "lourd"
    coachs = [c for c in faux.corps if c["max_tokens"] > 1000]
    assert coachs and all(c["priority"] == PRIORITE_COACH29 for c in coachs)
    assert all(c["messages"][-1]["content"][0]["type"] == "text" for c in coachs)       # the heavy turn, every time
    assert all(c["priority"] == PRIORITE_ACTEUR29 for c in faux.corps if c["max_tokens"] == 96 and "priority" in c)
    casse = cellule29(ouvrir, {**TEXTES, "acteur": "BROKEN"}, "une-640", "seul", (None, None))
    assert resume29(casse)["erreurs"] == APPELS29 and "OSError" in casse["appels"][0]["erreur"]      # an error is a row


def test_calibration_un_moteur_par_reglage_installe_une_seule_fois(tmp_path):
    faux = FauxMoteur29()
    installes, relances, arretes, publies = [], [], [], []

    def serve(manifest, out):
        installes.append(manifest["arguments"])
        (out/"sglang.log").write_text("first start", encoding="utf-8")
        return SimpleNamespace(pid=4242)

    def relancer(args, out, env, ouvrir):
        relances.append((args, env))
        (out/"sglang.log").write_text("restart", encoding="utf-8")
        if len(relances) == 1:
            raise RuntimeError("SGLang exited (1)")
        return SimpleNamespace(pid=4243)
    manifest = {"revision": "abcdef0", "engine": "moteur", "arguments": ["sglang", "--chunked-prefill-size", "8192"],
                "textes": TEXTES}
    variantes = (("base", (), {}), ("cassee", ("--x",), {}), ("morceaux", ("--enable-priority-scheduling",),
                                                           {"--chunked-prefill-size": "256"}))
    rapport = calibrer29(manifest, tmp_path, serve, lambda: publies.append(len(installes)+len(relances)),
                         ouvrir=lambda r, timeout: Reponse29(faux, r, timeout), arreter=arretes.append, variantes=variantes,
                         environnement=lambda proc: {"PATH": "/engine/bin", "PID": str(proc.pid)}, relancer=relancer)
    assert installes == [["sglang", "--chunked-prefill-size", "8192"]]             # installed and prepared once
    assert [a for a, _ in relances] == [["sglang", "--chunked-prefill-size", "8192", "--x"],
                                        ["sglang", "--chunked-prefill-size", "256", "--enable-priority-scheduling"]]
    assert all(env == {"PATH": "/engine/bin", "PID": "4242"} for _, env in relances)      # in the first start's environment
    assert publies == [1, 2, 3] and len(arretes) == 3 and arretes[1] is None       # stopped and published after each
    ecrit = json.loads((tmp_path/"calibration.json").read_bytes())
    assert ecrit == json.loads(json.dumps(rapport)) and [v["variante"] for v in ecrit["variantes"]] == ["base", "cassee", "morceaux"]
    base, cassee, morceaux = ecrit["variantes"]
    assert len(base["cellules"]) == len(CHARGES29)*len(FORMES29) and "erreur" not in base
    assert [c["charge"] for c in base["cellules"]] == [x for x in CHARGES29 for _ in FORMES29]
    assert "SGLang exited" in cassee["erreur"] and cassee["cellules"] == []       # one setting that fails loses only itself
    assert len(morceaux["cellules"]) == len(CHARGES29)*len(FORMES29)
    assert {p.name for p in tmp_path.glob("sglang-*.log")} == {"sglang-base.log", "sglang-cassee.log", "sglang-morceaux.log"}
    assert {c.get("priority") for c in faux.corps} == {None, PRIORITE_ACTEUR29, PRIORITE_COACH29}


def test_campagne_des_morceaux_quatre_tailles_deux_formes(tmp_path):
    from evaluation.calibration29 import FORMES_MORCEAUX29, MORCEAUX29

    assert [v[0] for v in MORCEAUX29] == ["base", "morceaux-4096", "morceaux-2048", "morceaux-1024"]
    assert all(not ajouts and set(r) <= {"--chunked-prefill-size"} for _, ajouts, r in MORCEAUX29)       # nothing else moves
    assert set(FORMES_MORCEAUX29) <= set(FORMES29) and "systeme-768-grammaire" in FORMES_MORCEAUX29
    faux, lances = FauxMoteur29(), []

    def demarrer(args):
        lances.append(args)
        return SimpleNamespace(pid=1)
    manifest = {"revision": "abcdef0", "engine": "moteur", "campaign": "29-morceaux", "textes": TEXTES,
                "arguments": ["sglang", "--chunked-prefill-size", "8192", "--schedule-policy", "lpm"]}
    rapport = calibrer29(manifest, tmp_path, lambda m, out: demarrer(m["arguments"]), lambda: None,
                         ouvrir=lambda r, timeout: Reponse29(faux, r, timeout), arreter=lambda proc: None,
                         environnement=lambda proc: {}, relancer=lambda args, out, env, ouvrir: demarrer(args))
    assert [a[2] for a in lances] == ["8192", "4096", "2048", "1024"] and all(a[3:] == ["--schedule-policy", "lpm"] for a in lances)
    assert all(len(v["cellules"]) == len(CHARGES29)*len(FORMES_MORCEAUX29) for v in rapport["variantes"])
    assert {c.get("priority") for c in faux.corps} == {None}


def test_moteur_relance_dans_l_environnement_du_premier_demarrage(tmp_path, monkeypatch):
    import evaluation.calibration29 as module

    lances = []

    class Processus:
        pid, returncode = 77, None

        def poll(self):
            return None
    monkeypatch.setattr(module.subprocess, "Popen", lambda args, **options: lances.append((args, options)) or Processus())
    faux = FauxMoteur29()
    proc = module.relancer29(["sglang", "serve"], tmp_path, {"PATH": "/engine/bin"}, lambda r, timeout: Reponse29(faux, r, timeout))
    assert proc.pid == 77 and lances[0][0] == ["sglang", "serve"] and lances[0][1]["env"] == {"PATH": "/engine/bin"}
    assert lances[0][1]["start_new_session"] is True and (tmp_path/"sglang.log").is_file()

    class Mort(Processus):
        returncode = 3

        def poll(self):
            return 3
    monkeypatch.setattr(module.subprocess, "Popen", lambda args, **options: Mort())
    with pytest.raises(RuntimeError):
        module.relancer29(["sglang"], tmp_path, {}, lambda r, timeout: Reponse29(faux, r, timeout))


def test_paquet_de_la_calibration_ses_textes_et_aucun_agent(tmp_path):
    from agent.phase27 import ACTEUR27
    from agent.phase29 import GRAMMAIRE29
    from evaluation.bench_hf_rtx6000 import CAMPAIGNS29, pack

    assert CAMPAIGNS29 == ("29-calibration", "29-duel-a", "29-duel-b", "29-mcore", "29-vif-a", "29-vif-b", "29-morceaux",
                           "29-zero-a", "29-zero-b", "29-trio-a", "29-trio-b", "29-final-a", "29-final-b", "29-final-c",
                           "29-final-d", "29-mcore-final", "29-effort-a", "29-effort-b", "29-mcore-avant", "29-avant-a", "29-avant-b",
                           "29-avant-c", "29-avant-d", "29-rupture-a", "29-rupture-b", "29-vive-a")
    court = pack(tmp_path/"morceaux.tar.gz", "abcdef0", campaign="29-morceaux", engine_profile="a27")
    assert court["campaign"] == "29-morceaux" and court["arms"] == {} and "calibration29.json" in court["files"]
    meta = pack(tmp_path/"paquet.tar.gz", "abcdef0", campaign="29-calibration", engine_profile="a27")
    assert meta["campaign"] == "29-calibration" and meta["arms"] == {} and "calibration29.py" in meta["files"]
    assert "--chunked-prefill-size" in meta["arguments"] and "--enable-priority-scheduling" not in meta["arguments"]
    with tarfile.open(tmp_path/"paquet.tar.gz") as tar:
        textes = json.loads(tar.extractfile("calibration29.json").read())
    assert textes["acteur"] == ACTEUR27 and textes["regex"] == GRAMMAIRE29 and "def control(s)" in textes["coach"]
    assert set(textes) == {"acteur", "coach", "regex", "regex_court", "stable", "mobile", "tour_coach"}
    import re
    court = re.compile(textes["regex_court"])
    assert court.fullmatch("hold ArrowRight 300; tap Space") and not court.fullmatch("tap a; tap b; tap c")
    with pytest.raises(ValueError):
        pack(tmp_path/"autre.tar.gz", "abcdef0", campaign="29-calibration", engine_profile="a20")


def test_tranche_d_un_plan_et_depot_local_des_preuves(tmp_path):
    from evaluation.bench_hf_rtx6000 import depot_local, plan, trancher

    jeux = {f"jeu{k}": {"http": True} for k in range(5)}
    jobs = plan({"campaign": "29-duel-a", "arms": {"27-final": "", "29-grille": ""}, "games": jeux}, False)
    assert len(jobs) == 10 and {graine for *_, graine, _ in jobs} == {40507} and trancher(jobs, "") is jobs
    assert [j[0] for j in jobs[:4]] == ["27-final", "29-grille", "29-grille", "27-final"]      # the first arm turns
    paires, impaires = trancher(jobs, "0/2"), trancher(jobs, "1/2")
    assert {j[1] for j in paires} == {"jeu0", "jeu2", "jeu4"} and {j[1] for j in impaires} == {"jeu1", "jeu3"}
    assert sorted(paires+impaires) == sorted(jobs) and all(len([j for j in paires if j[1] == jeu]) == 2 for jeu in ("jeu0", "jeu4"))
    with pytest.raises(ValueError):
        trancher(jobs, "2/2")
    banc = plan({"campaign": "29-mcore", "arms": {"27-final": "", "29-grille": ""}, "games": jeux}, False)
    assert len(banc) == 20 and {graine for *_, graine, _ in banc} == {40507, 40508}       # both arms, two seeds
    assert all({j[0] for j in banc if j[1:3] == paire} == {"27-final", "29-grille"} for paire in {j[1:3] for j in banc})
    sortie = tmp_path/"sortie"
    sortie.mkdir()
    (sortie/"duel.json").write_text("{}", encoding="utf-8")
    (sortie/"boot.tmp").write_text("x", encoding="utf-8")
    publier = depot_local(tmp_path/"volume"/"run", sortie)
    publier()
    (sortie/"duel.json").write_text('{"episodes": []}', encoding="utf-8")
    publier()
    assert [p.name for p in (tmp_path/"volume"/"run").iterdir()] == ["duel.json"]
    assert (tmp_path/"volume"/"run"/"duel.json").read_text(encoding="utf-8") == '{"episodes": []}'


def test_lanceur_modal_meme_paquet_aucun_jeton(monkeypatch):
    import inspect

    import evaluation.lancer_modal29 as lanceur
    import evaluation.modal_banc29 as banc

    assert banc.CARTE29 == "RTX-PRO-6000" and banc.IMAGE29.startswith("mcr.microsoft.com/playwright/python:")
    assert set(lanceur.CAMPAGNES29) == {"29-calibration", "29-duel-a", "29-duel-b", "29-mcore", "29-vif-a", "29-vif-b",
                                        "29-morceaux", "29-zero-a", "29-zero-b", "29-trio-a", "29-trio-b", "29-final-a",
                                        "29-final-b", "29-final-c", "29-final-d", "29-mcore-final", "29-effort-a",
                                        "29-effort-b", "29-mcore-avant", "29-avant-a", "29-avant-b",
                                        "29-avant-c", "29-avant-d", "29-rupture-a", "29-rupture-b", "29-vive-a"}
    from evaluation.bench_hf_rtx6000 import DUEL_GRAINES29, FINALE29, TRIO29, VIF29, ZERO29, plan, trancher

    jeux = {f"jeu{k}": {"http": True} for k in range(5)}
    banc_final = plan({"campaign": "29-mcore-final", "arms": dict.fromkeys(FINALE29, ""), "games": jeux}, False)
    assert len(banc_final) == 30 and {j[2] for j in banc_final} == {40507, 40508}        # three arms, two seeds
    assert FINALE29[0] == "27-final" and len({DUEL_GRAINES29[f"29-final-{x}"] for x in "abcd"}) == 4
    assert VIF29 == ("29-grille", "29-vif") and DUEL_GRAINES29["29-vif-a"] != DUEL_GRAINES29["29-vif-b"]
    assert ZERO29 == ("29-grille", "29-zero") and DUEL_GRAINES29["29-zero-a"] != DUEL_GRAINES29["29-zero-b"]
    trio = plan({"campaign": "29-trio-a", "arms": dict.fromkeys(TRIO29, ""), "games": jeux}, False)
    assert TRIO29 == ("29-grille", "29-zero", "29-essais") and len(trio) == 15
    assert [j[0] for j in trio[:6]] == ["29-grille", "29-zero", "29-essais", "29-zero", "29-essais", "29-grille"]
    assert all({j[0] for j in trancher(trio, f"{k}/3") if j[1] == jeu} == set(TRIO29)
               for k in range(3) for jeu in {j[1] for j in trancher(trio, f"{k}/3")})     # a slice keeps its games whole
    liste = json.dumps([{"app_id": "a", "state": "stopped"}, {"app_id": "b", "state": "ephemeral (detached)"},
                        {"app_id": "c", "state": "deployed"}])
    assert lanceur.en_cours29(liste) == 2 and lanceur.en_cours29("") == 0 and lanceur.CARTES_MAX29 < 10
    source = inspect.getsource(lanceur.main)
    assert "en_cours29(liste.stdout) >= CARTES_MAX29" in source                              # under the workspace's ten cards
    assert 'env.pop("HF_TOKEN", None)' in source and "pack(paquet, revision" in source      # the HF bundle, no credential
    assert "--evidence-dir" in inspect.getsource(banc) and 'if k != "HF_TOKEN"' in inspect.getsource(banc)
