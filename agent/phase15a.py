"""Asynchronous, per-episode visual program synthesis with a VLM fallback."""
from __future__ import annotations

import base64
import io
import json
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
from urllib.request import ProxyHandler, Request, build_opener

from PIL import Image
from gga.protocol import validate

from agent.autopilot15 import (
    Controle15, annoter15, clusters15, compiler15, delta15, geometrie15,
    pixels15, reparer15, schema15, table_clusters15, verifier_replay15,
)
from agent.phase14b import AgentPhase14B
from agent.protocole import Action


class Architecte15:
    def __init__(self):
        self.opener = build_opener(ProxyHandler({}))
        self.url = "http://127.0.0.1:8891/v1/chat/completions"

    def preparer(self, images, clusters, cap, ops, brief, geometrie):
        if not clusters:
            raise ValueError("Aucun cluster exploitable")
        blocs = []
        for jpeg in images[-1:]:
            with Image.open(io.BytesIO(jpeg)) as image:
                sortie = io.BytesIO()
                annoter15(image, clusters).save(sortie, "JPEG", quality=83)
            blocs.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," +
                         base64.b64encode(sortie.getvalue()).decode("ascii")}})
        touches = tuple(cap.cles.values())
        schema = schema15(clusters, touches, ops)
        terrain = ({"step_px": geometrie.step_px, "discret": geometrie.discret}
                   if geometrie is not None else None)
        contexte = {
            "brief": brief[:800], "legal_keys": touches, "has_pointer": bool(ops),
            "clusters": table_clusters15(clusters), "terrain": terrain,
        }

        def proposer(diagnostic, precedent):
            texte = (
                "Synthesize one bounded controller grounded in the marked cluster IDs and public controls. "
                "Choose grid_bfs for a tile game or reflex_action for a moving scene. The avatar is the body "
                "controlled by the player, not HUD, text or background. Pick reachable goals, distinguish "
                "walls/hazards from a backdrop, use empty goal_ids to explore when the goal is hidden. "
                "For a mouse target choose h to hold or c for a discrete click only if supported. "
                "Map up/down/left/right explicitly and use null for absent controls. Return strict JSON.\n"
                + json.dumps(contexte, separators=(",", ":"), ensure_ascii=False)
            )
            if diagnostic:
                texte += ("\nCounterexample: " + diagnostic[:480] +
                          "\nRepair the diagnosed fields, and do not repeat the same assignment. Previous JSON: "
                          + precedent[:500])
            data = {"model": "inkling", "temperature": 0., "max_tokens": 1536,
                    "response_format": {"type": "json_schema", "json_schema": {
                        "name": "controller", "strict": True, "schema": schema}},
                    "messages": [{"role": "user", "content": [{"type": "text", "text": texte}, *blocs]}]}
            req = Request(self.url, data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
            with self.opener.open(req, timeout=25) as f:
                choix = json.load(f)["choices"][0]
            if choix.get("finish_reason") == "length":
                raise ValueError("Réponse Architecte tronquée")
            return choix["message"].get("content") or ""
        return proposer


def synthesiser15(architecte, images, reserves, cap, ops, taille, brief, transitions=()):
    t0 = perf_counter()
    frames = tuple(map(pixels15, images))
    garde = tuple(map(pixels15, reserves))
    clusters = clusters15(frames)
    geometrie_source = tuple(pixels15(jpeg, 256, Image.Resampling.BILINEAR) for jpeg in images)
    geom = geometrie15(geometrie_source, transitions, frames[0].shape[:2])
    if not clusters:
        return None, clusters, geom, [{"valide": False, "diagnostic": "Aucun cluster disponible"}], 0.
    proposer = architecte.preparer(images, clusters, cap, ops, brief, geom)
    w, h = taille
    def verifier(p):
        return verifier_replay15(
            p, clusters, garde, geom, lambda p, plan: compiler15(p, plan, cap, ops, w, h),
            lambda action: validate(action.tool, action.params, w, h))
    programme, preuves = reparer15(proposer, verifier, clusters, tuple(cap.cles.values()), ops)
    return programme, clusters, geom, preuves, 1000 * (perf_counter() - t0)


class AgentAutoPilot15(AgentPhase14B):
    def __init__(self, *args, **kwargs):
        self.pool15 = ThreadPoolExecutor(max_workers=1, thread_name_prefix="architecte15")
        self.architecte15 = Architecte15()
        super().__init__(*args, **kwargs)

    def etat13b(self):
        super().etat13b()
        self.futur15 = None
        self.controle15 = None
        self.replay15 = []
        self.transitions15 = []
        self.precedent15 = None
        self.prochain15 = 0.
        self.deja_propose15 = False
        self.resultats15 = []
        self.latences15 = []
        self.raison15 = []
        self.prec_action15 = None

    def fermer11(self):
        self.pool15.shutdown(wait=False, cancel_futures=True)
        super().fermer11()

    def _collecter15(self, obs, vue, delta, t):
        if self.precedent15 is not None and len(self.transitions15) < 180:
            held = obs.held or {}
            mouvement = bool(held.get("keys") or held.get("buttons") or
                             self.prec_action15 is not None and self.prec_action15.tool == "sequence")
            self.transitions15.append((mouvement, delta))
        self.precedent15 = vue
        if not self.deja_propose15 and len(self.replay15) < 10 and t >= self.prochain15:
            self.replay15.append(obs.image)
            self.prochain15 = t + .8

    def _lancer15(self, obs, t, w, h):
        if self.deja_propose15 or len(self.replay15) < 10 or not self.cap:
            return
        # No selection on the seven held-out frames before the dry run.
        indices = (2, 3, 4)
        plan = tuple(self.replay15[i] for i in indices)
        reserves = tuple(j for i, j in enumerate(self.replay15) if i not in indices)
        brief = (str(obs.info.get("description") or "") + "\n" + str(obs.info.get("controls") or ""))
        self.futur15 = self.pool15.submit(
            synthesiser15, self.architecte15, plan, reserves, self.cap, self.ops12,
            (w, h), brief, tuple(self.transitions15))
        self.deja_propose15 = True

    def _recevoir15(self, t):
        if self.futur15 is None or not self.futur15.done():
            return
        try:
            p, clusters, g, preuves, ms = self.futur15.result()
        except (OSError, ValueError, TypeError) as exc:
            self.resultats15 = [{"valide": False, "diagnostic": str(exc)}]
        else:
            self.resultats15 = preuves
            self.statistiques["architecte_ms15"] = ms
            if p:
                self.controle15 = Controle15(p, clusters, g, t, t)
                self.a_venir = None
                self.macro_prete = None
                self.statistiques["architecte_valide15"] += 1
        self.futur15 = None
        self.replay15.clear()

    def _step10(self, obs, tools, maintenant):
        if self.est_nouvelle_partie(obs):
            self.reinitialiser_partie(obs)
        t = float(obs.elapsed_s)
        w, h = int(obs.info.get("width", 1600)), int(obs.info.get("height", 1000))
        if obs.image and (not self.deja_propose15 or self.futur15 is not None or self.controle15 is not None):
            cpu = perf_counter()
            vue = pixels15(obs.image)
            avant = self.precedent15
            delta = delta15(avant, vue) if avant is not None else 0.
            self._collecter15(obs, vue, delta, t)
            self._recevoir15(t)
            self._lancer15(obs, t, w, h)
            if self.controle15:
                self._recevoir_coach12(maintenant)
                if self.controle15.programme.mode == "grid_bfs" and self.prec_action15 and obs.program_left_s > .21:
                    plan, raison, _ = self.controle15.tick(vue, t, delta, self.etat_semantique)
                    action = Action("skip", {}, {"phase":"autopilot15grille_en_cours"}) if not raison else None
                else:
                    plan, raison, _ = self.controle15.tick(vue, t, delta, self.etat_semantique)
                    action = compiler15(self.controle15.programme, plan, self.cap, self.ops12, w, h) if plan else None
                if action is not None:
                    try:
                        validate(action.tool, action.params, w, h)
                    except (TypeError, ValueError):
                        action, raison = None, "contrat_sdk"
                self.latences15.append(1000*(perf_counter()-cpu))
                if raison:
                    self.raison15.append(raison)
                    self.controle15 = None
                    self.macro_prete = None
                    self.programme_fin13b = 0.
                elif action is not None:
                    self.statistiques["autopilot_decisions15"] += 1
                    self.statistiques["decisions"] += 1
                    self.tour += 1
                    self.prec_action15 = action
                    self.dernier_temps = t
                    # Preserve episode diagnostics while the trusted CPU controller owns the input.
                    return self._commander10(action)
        self.prec_action15 = super()._step10(obs, tools, maintenant)
        return self.prec_action15


Agent = AgentAutoPilot15
