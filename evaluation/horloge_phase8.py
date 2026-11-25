"""Measure the browser's render/keyboard clock without passing it to the agent."""
from __future__ import annotations

import bisect
from time import perf_counter
from evaluation.navigateur import quantiles_ms

SCRIPT_HORLOGE = """() => {
    const trame = [], entrees = [];
    let actif = true;
    function enregistrer(t) {
        if (!actif) return;
        if (trame.length < 40000) trame.push(t);
        requestAnimationFrame(enregistrer);
    }
    function touche(e) {
        if (entrees.length < 12000)
            entrees.push([e.type, e.code, performance.now()]);
    }
    addEventListener('keydown', touche, true);
    addEventListener('keyup', touche, true);
    requestAnimationFrame(enregistrer);
    window.__ggaHorlogePhase8 = {vider() {
        actif = false;
        removeEventListener('keydown', touche, true);
        removeEventListener('keyup', touche, true);
        return {trame, entrees};
    }};
}"""


async def ancrage(page):
    debut = perf_counter()
    navigateur = float(await page.evaluate("performance.now()"))
    fin = perf_counter()
    return {"hote_ms": 500 * (debut + fin), "page_ms": navigateur, "aller_retour_ms": 1000 * (fin - debut)}


def rapprocher(debut, fin, p):
    dh = fin["hote_ms"] - debut["hote_ms"]
    if dh <= 0:
        return debut["page_ms"]
    part = (p - debut["hote_ms"]) / dh
    return debut["page_ms"] + part * (fin["page_ms"] - debut["page_ms"])


def decrire_horloge(tours, navigateur, ancrages):
    debut, fin = ancrages
    trames, entrees = navigateur["trame"], navigateur["entrees"]
    retards_trame, captures_joue, pressions, absentes = [], [], [], 0
    curseur = 0
    for t in tours:
        if "capture_debut_ms" not in t:
            continue
        temps_page = rapprocher(debut, fin, t["capture_fin_ms"])
        indice = bisect.bisect_right(trames, temps_page)
        if indice:
            retards_trame.append(max(0., temps_page - trames[indice - 1]))
            # rAF donne un indicateur de cadence, sans garantir le contenu exact du JPEG.
            t["age_raf_capture_fin_ms"] = round(retards_trame[-1], 3)
        if "down_debut_ms" not in t:
            continue
        touche = t["touche"]
        if len(touche) == 1:
            touche = ("Key"+touche.upper()) if touche.isascii() and touche.isalpha() else touche
            touche = ("Digit"+touche) if touche.isascii() and touche.isdigit() else touche
        navigateur_down = None
        for j in range(curseur, len(entrees) - 1):
            d, u = entrees[j:j+2]
            if d[:2] == ["keydown", touche] and u[:2] == ["keyup", touche]:
                navigateur_down = d[2]
                appui = u[2] - d[2]
                curseur = j+2
                t["duree_dom_ms"] = round(appui, 3)
                t["capture_vers_dom_ms_estime"] = round(navigateur_down - rapprocher(debut, fin, t["capture_debut_ms"]), 3)
                pressions.append(appui)
                captures_joue.append(t["capture_vers_dom_ms_estime"])
                break
        if navigateur_down is None:
            absentes += 1
    cadence = [b-a for a,b in zip(trames,trames[1:])]
    sauts = sum(max(0, round(v / (1000/60))-1) for v in cadence if v >= 25)
    scores = [abs(t["duree_dom_ms"]-t["maintien_demande_ms"]) for t in tours if "duree_dom_ms" in t]
    return {
        "trames_raf":len(trames), "ecarts_raf_ms":quantiles_ms(cadence),
        "trames_raf_manquantes_estime_60hz":sauts,
        "ecart_appui_dom_ms":quantiles_ms(scores),
        "appui_dom_ms":quantiles_ms(pressions), "appuis_sans_paire_dom":absentes,
        "capture_vers_dom_ms_estime":quantiles_ms(captures_joue),
        "retard_arrivee_creneau_ms":quantiles_ms([t["retard_creneau_ms"] for t in tours]),
        "capture_ms":quantiles_ms([t["capture_fin_ms"]-t["capture_debut_ms"] for t in tours if "capture_debut_ms" in t]),
        "age_raf_capture_fin_ms_estime":quantiles_ms(retards_trame),
        "actions_retenues_apres_delai":sum(t.get("ignore_retard",False) for t in tours),
        "ancrages":ancrages,
    }
