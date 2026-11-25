"""Candidat visuel : acteur reactif et coach facultatif en arriere-plan."""

from __future__ import annotations

import io
import json
import os
import re
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageChops, ImageStat

from agent.agent import Agent as Baseline
from agent.protocole import Action, Observation, ToolSpec, grille_vers_pixels
from agent.vision_locale import NavigationVisuelle, cible_saillante

VERSION_CANDIDAT = "candidat-visuel"
DIRECTIONS_CANDIDAT = ("ArrowRight", "ArrowDown", "ArrowLeft", "ArrowUp")


class AgentCandidat(Baseline):
    def __init__(
        self, coach=None, *, vision_reactive: bool = False, navigation_visuelle: bool = False,
    ) -> None:
        super().__init__()
        chemin = os.environ.get("GGA_MODELE")
        self.coach = coach
        self.vision_reactive = vision_reactive
        self.navigation = NavigationVisuelle() if navigation_visuelle else None
        if self.coach is None and chemin:
            try:
                self.coach = CoachVisuel(Path(chemin))
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                print(f"Coach indisponible ({type(exc).__name__}): {exc}", flush=True)
        self.executant = ThreadPoolExecutor(max_workers=1) if self.coach is not None else None
        self.demande: tuple[int, float, Future] | None = None
        self.generation_vision = 0
        self.reinitialiser_vision()

    def reinitialiser_vision(self) -> None:
        self.generation_vision += 1
        self.derniere_image = None
        self.image_titre = None
        self.dernier_echantillon = self.debut_immobile = -1.0
        self.prochaine_relance = self.prochain_conseil = 0.0
        self.tentatives = 0
        if self.navigation is not None:
            self.navigation.reinitialiser()

    def reinitialiser_partie(self, obs: Observation) -> None:
        super().reinitialiser_partie(obs)
        self.reinitialiser_vision()

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        action = super().step(obs, tools)
        return Action(action.tool, action.params, {**action.meta, "version": VERSION_CANDIDAT})

    def _choisir_action(self, obs: Observation, outils_disponibles: set[str], doit_demarrer: bool) -> Action:
        repli = super()._choisir_action(obs, outils_disponibles, doit_demarrer)
        if doit_demarrer:
            self.reinitialiser_vision()
        titre = self._observer(obs)
        if self.tour == 1 or doit_demarrer:
            return repli

        info = obs.info
        controles = str(info.get("controls", "")).lower()
        largeur, hauteur = int(info.get("width", 1600)), int(info.get("height", 1000))
        t = obs.elapsed_s
        immobile = self.debut_immobile >= 0 and t - self.debut_immobile >= 3
        if t >= self.prochaine_relance and (immobile or titre and t >= 1.0):
            relance = self._essayer_relance(controles, outils_disponibles, titre, largeur, hauteur)
            if relance is not None:
                self.prochaine_relance = t + 1.6
                if self.navigation is not None:
                    self.navigation.interrompre()
                return relance

        programme_en_cours = obs.program_left_s > 0 and "skip" in outils_disponibles
        if (
            self.vision_reactive and not programme_en_cours and "sequence" in outils_disponibles
            and re.search(r"hold the left mouse button (?:over|on)\b", controles)
        ):
            cible = cible_saillante(obs.image, largeur, hauteur)
            if cible is not None:
                x, y = cible
                return Action("sequence", {
                    "steps": [{"buttons": ["left"], "x": x, "y": y, "duration_ms": 0}],
                }, {"phase": "pointage_visuel"})
        conseil = self._conseil(
            obs, outils_disponibles, largeur, hauteur, appliquer=not programme_en_cours,
        )
        if programme_en_cours:
            return Action("skip", {}, {"phase": "programme_en_cours"})
        if conseil is not None:
            if self.navigation is not None:
                self.navigation.reinitialiser()
            return conseil
        if "sequence" in outils_disponibles and "hold the left mouse button" in controles:
            return self._tirer(t, largeur, hauteur)
        if "press_key" in outils_disponibles and ("one grid step" in controles or "turn-based" in controles):
            if self.navigation is not None and "arrow" in controles and "one grid step" in controles:
                touche = self.navigation.choisir(obs.image, obs.last_action.get("ok") is True)
                if touche is not None:
                    return Action("press_key", {"key": touche, "hold_ms": 80}, {"phase": "navigation_visuelle"})
            phase = int(t // 2) + int(t // 12)
            touche = DIRECTIONS_CANDIDAT[phase % len(DIRECTIONS_CANDIDAT)]
            return Action("press_key", {"key": touche, "hold_ms": 80}, {"phase": "exploration"})
        return repli

    def _observer(self, obs: Observation) -> bool:
        if obs.elapsed_s - self.dernier_echantillon < 0.4 - 1e-6:
            return False
        self.dernier_echantillon = obs.elapsed_s
        try:
            with Image.open(io.BytesIO(obs.image)) as image:
                image.draft("L", (48, 32))
                miniature = image.convert("L").resize((48, 32))
        except (OSError, ValueError):
            self.debut_immobile = -1.0
            return False
        if self.derniere_image is None:
            self.image_titre = miniature
            self.debut_immobile = obs.elapsed_s
        elif ImageStat.Stat(ImageChops.difference(miniature, self.derniere_image)).mean[0] > 1.5:
            self.debut_immobile = obs.elapsed_s
        self.derniere_image = miniature
        return ImageStat.Stat(ImageChops.difference(miniature, self.image_titre)).mean[0] <= 2

    def _essayer_relance(self, controles, outils, titre, largeur, hauteur) -> Action | None:
        options = []
        if "press space" in controles and "press_key" in outils:
            options.append(Action("press_key", {"key": "Space", "hold_ms": 100}))
        if "press any key" in controles and "press_key" in outils and titre:
            options.append(Action("press_key", {"key": "Enter", "hold_ms": 100}))
        if "press_key" in outils:
            touche = re.search(r"""press\s+['"]?([a-z])['"]?\s+to (?:restart|play again|retry)\b""", controles)
            if touche:
                options.append(Action("press_key", {"key": touche[1], "hold_ms": 100}))
        if "click" in outils and ("click play" in controles or "click ok" in controles):
            for y in (55, 65, 45, 75, 35, 85, 25):
                options.append(Action("click", {"x": largeur // 2, "y": hauteur * y // 100, "button": "left"}))
        if not options:
            return None
        action = options[self.tentatives % len(options)]
        self.tentatives += 1
        return Action(action.tool, action.params, {"phase": "relance"})

    def _tirer(self, t: float, largeur: int, hauteur: int) -> Action:
        phase = int(t) % len(DIRECTIONS_CANDIDAT)
        points = ((70, 50), (50, 70), (30, 50), (50, 30))
        etapes = []
        for indice in (phase, (phase + 1) % len(points)):
            x, y = points[indice]
            etapes.append({
                "keys": [DIRECTIONS_CANDIDAT[indice]], "buttons": ["left"],
                "x": largeur * x // 100, "y": hauteur * y // 100, "duration_ms": 350,
            })
        return Action("sequence", {"steps": etapes}, {"phase": "tir_continu"})

    def _conseil(self, obs, outils, largeur, hauteur, *, appliquer: bool) -> Action | None:
        if self.executant is None:
            return None
        conseil = None
        if self.demande is not None and self.demande[2].done():
            generation, temps, futur = self.demande
            valide = generation == self.generation_vision and 0 <= obs.elapsed_s - temps <= 4
            if appliquer or not valide:
                self.demande = None
            if appliquer and valide:
                try:
                    plan = futur.result()
                    if plan and "sequence" in outils:
                        conseil = Action("sequence", grille_vers_pixels({"steps": plan}, largeur, hauteur), {"phase": "coach"})
                except (RuntimeError, ValueError, OSError):
                    self.prochain_conseil = obs.elapsed_s + 5
        if self.demande is None and obs.elapsed_s >= self.prochain_conseil and obs.image:
            futur = self.executant.submit(
                self.coach, obs.image, str(obs.info.get("description", "")), str(obs.info.get("controls", "")),
            )
            self.demande = (self.generation_vision, obs.elapsed_s, futur)
            self.prochain_conseil = obs.elapsed_s + 1.0
        return conseil


def lire_plan(reponse: str) -> list[dict]:
    """Lit un plan court en coordonnées 0..999, et termine par tout relâcher."""
    try:
        plan = json.loads(reponse.strip())
    except ValueError:
        return []
    if not isinstance(plan, list) or not 1 <= len(plan) <= 3:
        return []
    for etape in plan:
        if not isinstance(etape, dict) or set(etape) - {"duration_ms", "keys", "buttons", "x", "y"}:
            return []
        duree = etape.get("duration_ms")
        if type(duree) is not int or not 50 <= duree <= 800:
            return []
        touches = etape.get("keys", [])
        if not isinstance(touches, list) or len(touches) > 3 or not all(
            isinstance(touche, str) and (
                touche in (*DIRECTIONS_CANDIDAT, "Space", "Enter", "Escape", "Backspace", "Shift")
                or re.fullmatch("[a-z0-9]", touche)
            ) for touche in touches
        ):
            return []
        boutons = etape.get("buttons", [])
        if not isinstance(boutons, list) or boutons not in ([], ["left"], ["right"]):
            return []
        if ("x" in etape) != ("y" in etape) or any(
            type(etape[axe]) is not int or not 0 <= etape[axe] <= 999 for axe in ("x", "y") if axe in etape
        ):
            return []
    return [*plan, {"duration_ms": 0}]


def precharger_poids(chemin: Path) -> None:
    """Amorce le cache disque des fichiers de poids montés dans Kaggle."""
    if not hasattr(os, "pread"):
        return
    taille_bloc = 8 * 1024 * 1024
    with ThreadPoolExecutor(max_workers=8) as lecteurs:
        for poids in sorted(chemin.glob("*.safetensors")):
            with poids.open("rb") as fichier:
                descripteur = fichier.fileno()

                def lire(position: int) -> None:
                    os.pread(descripteur, taille_bloc, position)

                for _ in lecteurs.map(lire, range(0, poids.stat().st_size, taille_bloc)):
                    pass


class CoachVisuel:
    def __init__(self, chemin: Path) -> None:
        import torch
        from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

        if not chemin.is_dir():
            raise FileNotFoundError(f"Poids locaux introuvables : {chemin}")
        if not torch.cuda.is_available():
            raise RuntimeError("Le coach visuel exige CUDA.")
        debut = time.perf_counter()
        self.torch = torch
        with ThreadPoolExecutor(max_workers=1) as chargement:
            precharge = chargement.submit(precharger_poids, chemin) if os.environ.get("GGA_PREFETCH") == "1" else None
            self.processor = AutoProcessor.from_pretrained(chemin, local_files_only=True)
            config = AutoConfig.from_pretrained(chemin, local_files_only=True)
            if precharge is not None:
                precharge.result()
        dequantifier = os.environ.get("GGA_DEQUANTIFIER") == "1" and bool(getattr(config, "quantization_config", None))
        if dequantifier:
            config.quantization_config["dequantize"] = True
        self.modele = AutoModelForImageTextToText.from_pretrained(
            chemin, config=config, local_files_only=True, dtype=torch.bfloat16, device_map="cuda",
        ).eval()
        if dequantifier:
            from compressed_tensors.offload import remove_dispatch

            remove_dispatch(self.modele)
        torch.cuda.synchronize()
        vram_gio = torch.cuda.max_memory_reserved() / 1024**3
        print(f"Coach chargé en {time.perf_counter() - debut:.2f} s, VRAM réservée {vram_gio:.2f} Gio", flush=True)

    def __call__(self, image: bytes, description: str, controles: str) -> list[dict]:
        with Image.open(io.BytesIO(image)) as source:
            cadre = source.convert("RGB")
        cadre.thumbnail((672, 448))
        consigne = (
            "Play this game from the screenshot. Start, resume or restart when the screen calls for it. "
            "Return a JSON array of up to 2 actions, no prose. "
            "Keyboard example: [{\"keys\":[\"Enter\"],\"duration_ms\":100}]. "
            "Click example: [{\"buttons\":[\"left\"],\"x\":500,\"y\":500,\"duration_ms\":100}]. "
            "Use key names from the controls, duration_ms 50..800, coordinates 0..999. Return [] if uncertain.\n"
            f"Objective: {description[:2000]}\nControls: {controles[:2000]}"
        )
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": consigne}]}]
        prefixe = "["
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        ) + prefixe
        entree = self.processor(text=prompt, images=[cadre], return_tensors="pt").to(self.modele.device)
        options = {"max_new_tokens": 96, "do_sample": False, "max_time": 3.0}
        if os.environ.get("GGA_PROMPT_LOOKUP") == "1":
            options["prompt_lookup_num_tokens"] = 16
        with self.torch.inference_mode():
            reponse = self.modele.generate(**entree, **options)
        texte = self.processor.decode(reponse[0, entree["input_ids"].shape[1]:], skip_special_tokens=True)
        return lire_plan(prefixe + texte)
