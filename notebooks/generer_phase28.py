"""Assemble the standalone Phase 28 agent and prepare its local offline notebook.

Arms: 28-core (27-final plus the coach's routing and spacing, the keys measured and translated, the marks on
panels), 28-full (28-core plus the measured API of the controllers, the HUD read by code and the transition
model of still screens), 28-net (the keys, the marks and the changes of the loop over the coach of Phase 27 as it
was asked), 28-final (the arm kept after the side-by-side benches). Nothing is pushed anywhere.
"""
import argparse
import json
from pathlib import Path

from notebooks.generer_phase11 import RACINE11
from notebooks.generer_phase15b import aplatir15b
from notebooks.generer_phase20 import cellule_jeux20, preparer_banc20, preparer_qualification_agent20
from notebooks.generer_phase22 import budget_gpu22
from notebooks.generer_phase27 import MOTEUR_A27, code27, code_bras27

MODULES28 = ("vision_api28.py", "phase28.py")
# what each arm switches on, over the loop of 27-final (controllers on, shield off)
BRAS28 = {"28-core": {"api": False, "echo": False}, "28-full": {"api": True, "echo": True}}
# The bricks of 28-core one at a time, for the side-by-side benches: none of the three (what is left is the start
# step, the reading of the coach's replies and the measures nobody uses), then each alone.
SANS28 = {"api": False, "echo": False, "etalon": False, "marques": False, "routage": False}
BRAS28.update({"28-nu": SANS28, "28-etalon": {**SANS28, "etalon": True}, "28-marques": {**SANS28, "marques": True},
               "28-routage": {**SANS28, "routage": True}})
# And the three changes of the loop itself one at a time, over an arm that has none of them (what is left of
# Phase 28 there: the reading of a controller written without its label, and the measures nobody uses).
SOCLE28 = {**SANS28, "depart": False, "menu": False, "reprise": False}
BRAS28.update({"28-socle": SOCLE28, "28-depart": {**SOCLE28, "depart": True}, "28-menu": {**SOCLE28, "menu": True},
               "28-reprise": {**SOCLE28, "reprise": True}})
# The two halves of the phase without the coach's routing: the loop of Phase 27 and its efforts as they were, with
# the keys and the marks only (28-briques), and with them and the three changes of the loop (28-net).
BRAS28.update({"28-briques": {**SOCLE28, "etalon": True, "marques": True},
               "28-net": {**SANS28, "etalon": True, "marques": True}})
# 28-net with the player's reply decoded under the command language.
BRAS28["28-grammaire"] = {**BRAS28["28-net"], "grammaire": True}
# And with the menus the coach read, read again by the fast player once the game moves (its one-word answer is
# decoded under a grammar too).
BRAS28["28-relecture"] = {**BRAS28["28-grammaire"], "relecture": True}
# The same two over the other bases, for whichever half of the phase the scores keep: the loop of Phase 27 alone
# (the controllers that play again come with the reading of the menus), the changes of the loop alone, the keys
# and the marks alone.
BRAS28.update({"28-socle-g": {**SOCLE28, "grammaire": True},         # (27-final, request for request, but the player's)
               # two changes of the player's request, measured on HF (campaign 28-latence) and not kept: its
               # stable text with the instructions (no more tokens cached, no faster), its replies of two commands
               "28-socle-gp": {**SOCLE28, "grammaire": True, "prefixe": True},     # at most (a shorter slow tail only)
               "28-socle-gc": {**SOCLE28, "grammaire": True, "court": True},
               "28-socle-gv": {**SOCLE28, "grammaire": True, "vive": True},        # a smaller picture while a keyboard game
                                                                                   # moves: measured on HF, no faster, not kept
               "28-socle-gpc": {**SOCLE28, "grammaire": True, "prefixe": True, "court": True},
               "28-socle-gr": {**SOCLE28, "reprise": True, "grammaire": True, "relecture": True},
               "28-nu-gr": {**SANS28, "grammaire": True, "relecture": True},
               "28-briques-gr": {**BRAS28["28-briques"], "reprise": True, "grammaire": True, "relecture": True}})
# The arm 28-final stands for. It was 28-full until the arms were played side by side with 27-final on the four
# public games (Kaggle, one engine start, ten minutes a game): 27-final 0.447, 28-core 0.440, 28-full 0.275 on one
# seed, 28-full 0.331 against 0.511 on another; and the three submissions of 28-full scored 0.168, 0.143 and 0.157
# against 0.188 for 27-final. The measured API of the controllers costs more than it gives on those games. Then
# 28-core until its fourteen runs and those of its bricks on the public games all stood below the three of
# 27-final, the arm with nothing of this phase included: what they shared was the coach asked at one effort
# whatever happened, where Phase 27 thought a controller through after one failed. 28-net asks as Phase 27 did
# (the routing, which never showed a gain, is out) and is 27-final, request for request, wherever its bricks and
# its changes of the loop have nothing to say.
FINAL28 = "28-net"


def code28(*, api=False, echo=False, **autres):
    source = code27(pilotes=True).rsplit("\nclass Agent(AgentPhase27):", 1)[0]
    source += "".join(aplatir15b(RACINE11/"agent"/nom, ("agent.",)) for nom in MODULES28)
    source += (
        "\nclass Agent(AgentPhase28):\n"
        "    def __init__(self, client=None):\n"
        f"        super().__init__(client, api={bool(api)!r}, echo={bool(echo)!r}"
        + "".join(f", {nom}={bool(valeur)!r}" for nom, valeur in sorted(autres.items()))+")\n"
    )
    compile(source, "phase28-agent.py", "exec")
    return source


def code_bras28(bras):
    return code28(**BRAS28[FINAL28 if bras == "28-final" else bras])


# The arm this phase is measured against, as it was submitted (Kaggle 59417982).
REFERENCE28 = ("27-final", "38b273c5f95a9d6157cf3d7a4db308e04c096fb1a346d54fbc39e680f2d791e4")
# What an arm leaves at the end of an episode, beside the counters every bench notebook already collects.
INSTRUMENTATION28 = '''
class Agent(Agent):
    def step(self, obs, tools):
        a = super().step(obs, tools)
        try:                                                 # who decided, at every decision: one letter and the
            if obs.elapsed_s < getattr(self, "banc_t28", -1.):          # game time in tenths of a second
                self.banc_qui28, self.banc_quand28, self.banc_ecran28 = [], [], []
            self.banc_t28 = obs.elapsed_s
            mot = str(a.meta.get("phase21") or "").split(":")[0].split(" ")[0]
            lettre = {"pilote": "p", "acteur": "a", "engage": "e", "depart": "d", "coach": "c", "sonde": "s", "repete": "r",
                      "tour": "t", "echo": "o", "": "-"}.get(mot, "?")
            self.banc_qui28 = getattr(self, "banc_qui28", [])+[lettre]
            self.banc_quand28 = getattr(self, "banc_quand28", [])+[int(round(10*obs.elapsed_s))]
            # the frame showed the opening layout (O: and the model was given that screen), the coach's reading
            # of a menu or a game over still held (m), a controller was live (j)
            ouverture = getattr(self, "sur_ouverture", False)
            menu = getattr(self, "etat_coach", "") in ("menu", "over") and obs.elapsed_s-getattr(self, "etat_coach_t", -1e9) <= 20.
            pilote = getattr(self, "pilotage", None)
            self.banc_ecran28 = getattr(self, "banc_ecran28", [])+[
                ("O" if getattr(self, "modele_joue", False) else "o") if ouverture else "-",
                "m" if menu else "-", "j" if pilote is not None and pilote.joue else "-"]
        except Exception:
            pass
        stats = a.meta.get("banc_phase13")
        if stats is not None and obs.info.get("remaining_s", 10) < 1.0:
            try:
                stats["qui28"] = "".join(self.banc_qui28)
                stats["quand28"] = list(self.banc_quand28)
                stats["ecran28"] = "".join(self.banc_ecran28)
                stats["faits28"] = [[round(f.t, 1), f.genre, f.texte[:110]]
                                    for f in self.journal27.choisir(("P", "R", "E", "S", "X", "T"))][-600:]
            except Exception as erreur:
                stats["faits28"] = [[0., "X", type(erreur).__name__]]
            try:
                stats["bilan28"] = self.bilan28() if hasattr(self, "bilan28") else self.bilan27()
                stats["journal28"] = self.journal27.condense(obs.elapsed_s)[:6000]
                pilote = getattr(self, "pilotage", None)
                stats["pilote28"] = {"source": (pilote.source or "")[:3000], "evenements": list(pilote.evenements)[-12:],
                                     "trace": [[q[:3] for q in t[:6]]+[c[:80]] for t, c in list(pilote.trace)[-6:]]
                                     } if pilote is not None else None
            except Exception as erreur:
                stats["bilan28"] = {"erreur": type(erreur).__name__}
        return a
'''


# This function is flattened into the offline bench. Nothing opens the GPU during generation.
def campagne_kaggle28(revision, hashes, codes, moteur, sortie, origine, volet, graines, jeux=()):
    """One engine start, then the arms on every game of the part, turn about: the four public games for
    ten minutes each (`public`), or the nine bench games for two minutes on each seed (`mcore`); `jeux`
    names some of them only. The report is rewritten after every episode; an error is written into it and
    does not lose what was played."""
    import os
    import time

    bras = tuple(codes)
    rapport = {"revision": revision, "hashes": hashes, "volet": volet, "graines": list(graines), "moteur": moteur}
    chemin = Path(sortie)/f"phase28-banc-{volet}-rapport.json"

    def ecrire():
        chemin.write_text(json.dumps(rapport, ensure_ascii=False, indent=2, default=str), encoding="utf8")

    serveur = SGLangSonde19(moteur, delai=900)
    try:
        with Surveillance18() as mesure:
            serveur.demarrer()
            rapport["boot_s"] = time.monotonic()-origine
            os.environ["GGA_PHASE11_BACKEND"] = "sglang"
            ecrire()
            try:
                if volet == "public":
                    DUREES14.update({jeu: 600 for jeu in DUREES14})
                    rapport["live"] = banc14(codes, sortie, graines=tuple(graines), bras=bras, prefixe="phase28-public",
                                             instrumentation=INSTRUMENTATION19+INSTRUMENTATION28,
                                             **({"jeux": tuple(jeux)} if jeux else {}))
                else:
                    plan = [(jeu, graine, 120) for graine in graines for jeu in JEUX_CORE22 if not jeux or jeu in jeux]
                    rapport["live"] = banc22(codes, sortie, plan, bras=bras, prefixe="phase28-mcore", traces=False,
                                             instrumentation=INSTRUMENTATION19+INSTRUMENTATION28)
            finally:
                rapport["pics"] = dict(mesure.pics)
    except Exception as exc:
        rapport["erreur"] = f"{type(exc).__name__}: {exc}"[:500]
        print(rapport["erreur"], flush=True)
    finally:
        serveur.arreter()
        rapport["duree_s"] = time.monotonic()-origine
        ecrire()
    return rapport


def preparer_banc28(source, destination, revision, volet, graines, *, slug=None, bras=("27-final", "28-final"),
                    jeux=()):
    """An offline, private Kaggle notebook that plays 27-final (as submitted) and arms of this phase side by
    side: the same engine start, the same machine, the same games and seeds, the arms turn about. Built on
    the bench notebook of Phases 20 and 22 (the SDK's own game loop and worker, the offline browser)."""
    import ast
    import base64
    import hashlib
    import inspect
    import os
    import re
    import zlib

    if volet not in ("public", "mcore") or not graines or not bras or not set(bras) <= {REFERENCE28[0], "28-final", *BRAS28}:
        raise ValueError("Unknown part or arm, or no seed")
    slug = slug or f"gga-phase28-banc-{volet}-{revision[:7]}"
    choisis = tuple(jeux)
    codes = {b: code_bras27(b) if b == REFERENCE28[0] else code_bras28(b) for b in bras}
    if REFERENCE28[0] in codes and hashlib.sha256(codes[REFERENCE28[0]].encode()).hexdigest() != REFERENCE28[1]:
        raise ValueError("The reference arm is not the one that was submitted")
    resultat = preparer_banc20(source, destination, revision, "inedits", codes, moteur=MOTEUR_A27, slug=slug)
    chemin = destination/(slug+".ipynb")
    nb = json.loads(chemin.read_bytes())
    cellule = nb["cells"][-1]
    avant, marque, appel = cellule["source"].rpartition("etat20 = campagne20(")
    if not marque:
        raise ValueError("Unexpected bench notebook")
    call = ast.parse("campagne20("+appel).body[0].value
    args = ", ".join(ast.get_source_segment("campagne20("+appel, x) for x in [*call.args[:5], call.args[6]])
    # The arms share most of their source (the whole loop of Phase 27, and between arms of this phase all but the
    # last lines): what they share is stored once, and Kaggle's limit of one megabyte of source holds four arms.
    commun = os.path.commonprefix(list(codes.values()))
    commun = commun[:commun.rfind("\n")+1]
    emballer = lambda texte: base64.b64encode(zlib.compress(texte.encode(), 9)).decode()
    restes = {b: emballer(c[len(commun):]) for b, c in codes.items()}
    paquets = (f"commun28 = zlib.decompress(base64.b64decode({emballer(commun)!r})).decode()\n"
               f"codes20 = {{b: commun28+zlib.decompress(base64.b64decode(p)).decode() for b, p in {restes!r}.items()}}\n")
    avant, remplaces = re.subn(r"codes20 = \{b: zlib\.decompress\(base64\.b64decode\(p\)\)\.decode\(\) for b, p in \{.*?\}\.items\(\)\}\n",
                               lambda _: paquets, avant, count=1, flags=re.S)
    if remplaces != 1:
        raise ValueError("Unexpected bench notebook")
    cellule["source"] = (avant+aplatir15b(RACINE11/"evaluation/banc_elargi22.py", ("evaluation.",))
                         + "\nINSTRUMENTATION28 = "+repr(INSTRUMENTATION28)+"\n"+inspect.getsource(campagne_kaggle28)
                         + f"\netat28 = campagne_kaggle28({args}, {volet!r}, {tuple(graines)!r}, {choisis!r})\n")
    compile(cellule["source"], slug, "exec")
    jeux, empreintes = cellule_jeux20(RACINE11/"evaluation/jeux_banc22")
    jeux["id"] = "phase22-jeux"
    jeux["source"] = jeux["source"].replace("/kaggle/working/jeux_banc20", "/kaggle/working/jeux_banc22")
    nb["cells"].insert(-1, jeux)
    chemin.write_text(json.dumps(nb, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    if chemin.stat().st_size >= 1_000_000:
        raise ValueError("The notebook is over Kaggle's limit of one megabyte of source")
    episodes = len(bras)*(len(choisis) or (4 if volet == "public" else 9))*len(graines)
    resultat.update(volet=volet, graines=list(graines), episodes=episodes, jeux_banc22=empreintes,
                    prevision_s=600+episodes*(660 if volet == "public" else 135))
    (destination/"empreintes.json").write_text(json.dumps(resultat, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    return resultat


def preparer28(source, destination, revision, bras="28-final"):
    """The private qualification notebook of an arm: 28-final, or another arm of this phase under its own name
    (the official gateway serves that arm alone, as it would a candidate)."""
    if bras != "28-final" and bras not in BRAS28:
        raise ValueError("Unknown arm")
    candidat = f"gga-phase28-qualif-{revision[:7]}" if bras == "28-final" else f"gga-phase{bras}-qualif-{revision[:7]}"
    preparer_qualification_agent20(source, destination/candidat, revision, code_bras28(bras),
                                   racine=RACINE11, moteur=MOTEUR_A27, slug=candidat, phase="28")
    plan = {"notebooks": [candidat], "a_lancer": [], "soumissions": "Save & Run vert requis",
            "moteur": MOTEUR_A27["nom"], **budget_gpu22(108000, 0, qualifications=(900,))}
    (destination/"plan-gpu.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--banc", choices=("public", "mcore"), help="a side-by-side bench notebook instead")
    parser.add_argument("--graines", type=int, nargs="*", default=[40507, 40508])
    parser.add_argument("--slug")
    parser.add_argument("--qualif", default="28-final", help="the arm the qualification notebook serves")
    parser.add_argument("--bras", nargs="*", default=["27-final", "28-final"])
    parser.add_argument("--jeux", nargs="*", default=[], help="some games of the part only")
    args = parser.parse_args()
    if args.banc:
        slug = args.slug or f"gga-phase28-banc-{args.banc}-{args.revision[:7]}"
        bilan = preparer_banc28(args.source, args.destination/slug, args.revision, args.banc, args.graines, slug=slug,
                                bras=tuple(args.bras), jeux=tuple(args.jeux))
        print({k: bilan[k] for k in ("volet", "graines", "episodes", "prevision_s", "bras")})
    else:
        print(preparer28(args.source, args.destination, args.revision, args.qualif))
