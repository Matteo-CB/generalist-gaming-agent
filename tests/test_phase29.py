"""Phase 29, stage 1: the calibration of the engine (what the player's request costs, shape by shape)."""
import json
import tarfile
import threading
from types import SimpleNamespace

import pytest

from evaluation.calibration29 import (APPELS29, FORMES29, PRIORITE_ACTEUR29, PRIORITE_COACH29, VARIANTES29, amorce29,
                                      arguments29, calibrer29, cellule29, requete_acteur29, requete_coach29, resume29,
                                      textes29)

TEXTES = textes29("INSTRUCTIONS OF THE PLAYER", "INSTRUCTIONS OF THE COACH", "(tap a|tap b)")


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
    reference = requete_acteur29(TEXTES, "a27", 3)
    contenu = reference["messages"][-1]["content"]
    assert [p["type"] for p in contenu] == ["image_url", "image_url", "text"] and reference["stop"] == ["\n"]
    assert reference["messages"][0]["content"] == TEXTES["acteur"] and "regex" not in reference and "priority" not in reference
    assert contenu[-1]["text"].startswith("Brief: ") and contenu[-1]["text"].endswith("Your commands:")
    assert reference["chat_template_kwargs"] == {"enable_thinking": False} and reference["max_tokens"] == 96
    une = requete_acteur29(TEXTES, "une", 3)
    assert [p["type"] for p in une["messages"][-1]["content"]] == ["image_url", "text"]
    assert une["messages"][-1]["content"][-1] == contenu[-1]                  # the same text, one picture less
    assert une["messages"][-1]["content"][0] == contenu[1]                    # and the same picture of NOW
    assert requete_acteur29(TEXTES, "une", 4)["messages"][-1]["content"][0] != une["messages"][-1]["content"][0]
    petite = requete_acteur29(TEXTES, "une-384", 3)["messages"][-1]["content"][0]["image_url"]["url"]
    assert len(petite) < len(une["messages"][-1]["content"][0]["image_url"]["url"])
    systeme = requete_acteur29(TEXTES, "systeme-amorce-grammaire", 3, PRIORITE_ACTEUR29)
    tete = systeme["messages"][0]["content"]
    assert tete == TEXTES["acteur"]+"\n\nTHIS GAME:\n"+TEXTES["stable"] and systeme["regex"] == TEXTES["regex"]
    assert systeme["priority"] == PRIORITE_ACTEUR29 and systeme["messages"][-1]["content"][-1]["text"].startswith("Game time: ")
    # the head sent first is the head of every call that follows, token for token
    assert amorce29(TEXTES)["messages"][0]["content"] == tete and amorce29(TEXTES)["max_tokens"] == 1
    assert requete_acteur29(TEXTES, "systeme", 9)["messages"][0]["content"] == tete
    coach = requete_coach29(TEXTES, 2, PRIORITE_COACH29)
    assert [p["type"] for p in coach["messages"][-1]["content"]] == ["image_url"]*3+["text"]
    assert coach["chat_template_kwargs"]["reasoning_effort"] == "medium" and coach["priority"] == PRIORITE_COACH29
    assert set(FORMES29) >= {"a27", "une", "systeme-amorce", "une-grammaire"} and APPELS29 >= 20


class FauxMoteur29:
    """An engine that answers at once: every body it was sent, the cached tokens it would report."""

    def __init__(self):
        self.corps, self.verrou = [], threading.Lock()

    def __call__(self, requete, timeout):
        corps = json.loads(requete.data)
        with self.verrou:
            self.corps.append(corps)
        if corps["messages"][0]["content"] == "BROKEN":
            raise OSError("refused")
        sortie = {"choices": [{"message": {"content": "tap a"}, "finish_reason": "stop"}],
                  "usage": {"prompt_tokens": 1500, "completion_tokens": 3,
                            "prompt_tokens_details": {"cached_tokens": 768, "image_tokens": 500}}}
        return SimpleNamespace(read=lambda: json.dumps(sortie).encode(), __enter__=lambda s: s, __exit__=lambda *a: False)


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
    seule = cellule29(ouvrir, TEXTES, "systeme-amorce", False, (None, None))
    assert len(seule["appels"]) == 1+APPELS29 and seule["appels"][0]["amorce"] and seule["coach"] == []
    assert faux.corps[0]["max_tokens"] == 1 and all(c["max_tokens"] == 96 for c in faux.corps[1:])
    bilan = resume29(seule)
    assert bilan["n"] == APPELS29 and bilan["cache"] == 768 and bilan["sortie"] == 3. and bilan["erreurs"] == 0
    assert bilan["p50"] <= bilan["p90"]
    chargee = cellule29(ouvrir, TEXTES, "une", True, (PRIORITE_ACTEUR29, PRIORITE_COACH29))
    assert len(chargee["appels"]) == APPELS29 and len(chargee["coach"]) >= 1 and chargee["charge"] is True
    coachs = [c for c in faux.corps if c["max_tokens"] > 1000]
    assert coachs and all(c["priority"] == PRIORITE_COACH29 for c in coachs)
    assert all(c["priority"] == PRIORITE_ACTEUR29 for c in faux.corps if c["max_tokens"] == 96 and "priority" in c)
    casse = cellule29(ouvrir, {**TEXTES, "acteur": "BROKEN"}, "une", False, (None, None))
    assert resume29(casse)["erreurs"] == APPELS29 and "OSError" in casse["appels"][0]["erreur"]      # an error is a row


def test_calibration_un_moteur_par_reglage_tout_ecrit_et_publie_apres_chacun(tmp_path):
    faux = FauxMoteur29()
    lances, arretes, publies = [], [], []

    def serve(manifest, out):
        lances.append(manifest["arguments"])
        (out/"sglang.log").write_text("log of "+str(len(lances)), encoding="utf-8")
        if len(lances) == 2:
            raise RuntimeError("SGLang exited (1)")
        return SimpleNamespace(nom=len(lances))
    manifest = {"revision": "abcdef0", "engine": "moteur", "arguments": ["sglang", "--chunked-prefill-size", "8192"],
                "textes": TEXTES}
    variantes = (("base", (), {}), ("cassee", ("--x",), {}), ("morceaux", ("--enable-priority-scheduling",),
                                                           {"--chunked-prefill-size": "256"}))
    rapport = calibrer29(manifest, tmp_path, serve, lambda: publies.append(len(lances)),
                         ouvrir=lambda r, timeout: Reponse29(faux, r, timeout), arreter=arretes.append, variantes=variantes)
    assert lances == [["sglang", "--chunked-prefill-size", "8192"], ["sglang", "--chunked-prefill-size", "8192", "--x"],
                      ["sglang", "--chunked-prefill-size", "256", "--enable-priority-scheduling"]]
    assert publies == [1, 2, 3] and len(arretes) == 3 and arretes[1] is None       # stopped and published after each
    ecrit = json.loads((tmp_path/"calibration.json").read_bytes())
    assert ecrit == json.loads(json.dumps(rapport)) and [v["variante"] for v in ecrit["variantes"]] == ["base", "cassee", "morceaux"]
    base, cassee, morceaux = ecrit["variantes"]
    assert len(base["cellules"]) == 2*len(FORMES29) and "erreur" not in base
    assert [c["charge"] for c in base["cellules"]] == [False]*len(FORMES29)+[True]*len(FORMES29)
    assert "SGLang exited" in cassee["erreur"] and cassee["cellules"] == []       # one setting that fails loses only itself
    assert len(morceaux["cellules"]) == 2*len(FORMES29)
    assert {p.name for p in tmp_path.glob("sglang-*.log")} == {"sglang-base.log", "sglang-cassee.log", "sglang-morceaux.log"}
    priorites = {c.get("priority") for c in faux.corps}
    assert priorites == {None, PRIORITE_ACTEUR29, PRIORITE_COACH29}                # asked only where the engine sorts by it


def test_paquet_de_la_calibration_ses_textes_et_aucun_agent(tmp_path):
    from agent.phase27 import ACTEUR27
    from agent.phase28 import GRAMMAIRE28
    from evaluation.bench_hf_rtx6000 import CAMPAIGNS29, pack

    assert CAMPAIGNS29 == ("29-calibration",)
    meta = pack(tmp_path/"paquet.tar.gz", "abcdef0", campaign="29-calibration", engine_profile="a27")
    assert meta["campaign"] == "29-calibration" and meta["arms"] == {} and "calibration29.py" in meta["files"]
    assert "--chunked-prefill-size" in meta["arguments"] and "--enable-priority-scheduling" not in meta["arguments"]
    with tarfile.open(tmp_path/"paquet.tar.gz") as tar:
        textes = json.loads(tar.extractfile("calibration29.json").read())
    assert textes["acteur"] == ACTEUR27 and textes["regex"] == GRAMMAIRE28 and "def control(s)" in textes["coach"]
    assert set(textes) == {"acteur", "coach", "regex", "stable", "mobile", "tour_coach"}
    with pytest.raises(ValueError):
        pack(tmp_path/"autre.tar.gz", "abcdef0", campaign="29-calibration", engine_profile="a20")
