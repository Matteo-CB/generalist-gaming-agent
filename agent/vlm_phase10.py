"""Backends VLM de phase 10, utilisables avec des poids montés hors ligne."""
from __future__ import annotations

import base64
import io
import json
import os
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from pathlib import Path

PREFILL_BACKEND10 = '{"plan":['


def texte_plan10(texte, prefill):
    texte = str(texte).strip()
    if texte.startswith(("{", "[")):
        return texte
    return prefill + texte


class GemmaVLM10:
    def __init__(self, chemin, *, lookup=12, tokens=48, vision=140):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(chemin, local_files_only=True)
        self.mod = AutoModelForImageTextToText.from_pretrained(
            chemin, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda:0"},
            low_cpu_mem_usage=True)
        self.mod.eval()
        self.lookup, self.tokens, self.vision = lookup, tokens, vision

    def __call__(self, image, prompt, prefill):
        messages = [
            {"role":"user","content":[{"type":"text","text":prompt},{"type":"image"}]},
            {"role":"assistant","content":[{"type":"text","text":prefill}]},
        ]
        texte = self.processor.apply_chat_template(messages, tokenize=False, continue_final_message=True,
                                                   enable_thinking=False)
        entree = self.processor(text=texte, images=[image], max_soft_tokens=self.vision,
                                return_tensors="pt").to(self.mod.device, dtype=self.torch.bfloat16)
        options = {"max_new_tokens": self.tokens, "do_sample": False,
                   "stop_strings": ["}"], "tokenizer": self.processor.tokenizer}
        if self.lookup:
            options["prompt_lookup_num_tokens"] = self.lookup
        with self.torch.inference_mode():
            ids = self.mod.generate(**entree, **options)
        generation = self.processor.decode(ids[0, entree["input_ids"].shape[-1]:], skip_special_tokens=True)
        return texte_plan10(generation, prefill)


class SGLangVLM10:
    def __init__(self, endpoint="http://127.0.0.1:19010", *, model="phase10-qwen", tokens=48):
        url = urlsplit(endpoint)
        if url.scheme != "http" or url.hostname not in ("127.0.0.1", "::1") or url.username or url.query or url.fragment:
            raise ValueError("Le serveur VLM doit être une boucle locale.")
        self.url, self.model, self.tokens = endpoint.rstrip("/")+"/v1/chat/completions", model, tokens

    def __call__(self, image, prompt, prefill):
        flux = io.BytesIO()
        image.save(flux, format="JPEG", quality=80)
        url_image = "data:image/jpeg;base64," + base64.b64encode(flux.getvalue()).decode("ascii")
        corps = {
            "model":self.model, "temperature":0., "max_tokens":self.tokens,
            "chat_template_kwargs":{"enable_thinking":False}, "continue_final_message":True,
            "skip_special_tokens":True,
            "messages":[{"role":"user","content":[{"type":"text","text":prompt},
                          {"type":"image_url","image_url":{"url":url_image}}]},
                        {"role":"assistant","content":prefill}],
        }
        requete = Request(self.url, data=json.dumps(corps, ensure_ascii=False).encode(),
                          headers={"Content-Type":"application/json"}, method="POST")
        with urlopen(requete, timeout=8) as rep:
            d = json.load(rep)
        return texte_plan10(d["choices"][0]["message"].get("content") or "", prefill)


class LlamaVLM10(SGLangVLM10):
    """Même transport local pour le contrôle à modèle partagé sur la RTX locale."""

    def __init__(self, endpoint):
        super().__init__(endpoint, model="phase10-vlm")

    def _demander(self, image, prompt, *, tokens, schema=None):
        flux = io.BytesIO()
        image.save(flux, format="JPEG", quality=83)
        corps = {"model":self.model, "temperature":0., "max_tokens":tokens,
                 "chat_template_kwargs":{"enable_thinking":False},
                 "messages":[{"role":"user","content":[{"type":"text","text":prompt},
                    {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"
                          +base64.b64encode(flux.getvalue()).decode("ascii")}}]}]}
        if schema:
            corps["response_format"]={"type":"json_object","schema":schema}
        requete=Request(self.url,data=json.dumps(corps,ensure_ascii=False).encode(),
                        headers={"Content-Type":"application/json"},method="POST")
        with urlopen(requete,timeout=9) as rep:
            return json.load(rep)["choices"][0]["message"].get("content") or ""

    def __call__(self,image,prompt,prefill):
        schema={"type":"object","properties":{"plan":{"type":"array","minItems":4,"maxItems":8,
                  "items":{"type":"string","maxLength":16}}},"required":["plan"],"additionalProperties":False}
        return texte_plan10(self._demander(image,prompt,tokens=62,schema=schema),prefill)

    def conseil_phase8_brut(self,jpeg,description,controles):
        from PIL import Image
        with Image.open(io.BytesIO(jpeg)) as source:
            image=source.convert("RGB")
        image.thumbnail((672,448))
        consigne=(
            "Play this game from the screenshot. Start, resume or restart when the screen calls for it. "
            "Return a JSON array of up to 2 actions, no prose. "
            'Keyboard example: [{"keys":["Enter"],"duration_ms":100}]. '
            'Click example: [{"buttons":["left"],"x":500,"y":500,"duration_ms":100}]. '
            "Use key names from the controls, duration_ms 50..800, coordinates 0..999. Return [] if uncertain.\n"
            f"Objective: {description[:2000]}\nControls: {controles[:2000]}")
        return self._demander(image,consigne,tokens=96)


def charger_backend10():
    moteur = os.environ.get("GGA_PHASE10_BACKEND", "")
    if moteur == "sglang":
        return SGLangVLM10(os.environ.get("GGA_PHASE10_URL", "http://127.0.0.1:19010"))
    if moteur == "gemma":
        return GemmaVLM10(Path(os.environ["GGA_PHASE10_MODELE"]),
                          lookup=int(os.environ.get("GGA_PHASE10_LOOKUP", "12")),
                          tokens=int(os.environ.get("GGA_PHASE10_TOKENS", "48")),
                          vision=int(os.environ.get("GGA_PHASE10_VISION", "140")))
    if moteur == "relais":
        return lambda image, prompt, prefill: '{"plan":["A4","A4","A4","A4"]}'
    if moteur:
        raise ValueError(f"Backend phase 10 inconnu {moteur!r}.")
    return None
