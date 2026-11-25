"""Propose un contrôle horizontal depuis la géométrie de surfaces d'appui."""

from __future__ import annotations

from math import hypot

from agent.interception_visuelle import objets_visuels
from agent.protocole import Action
from agent.vision_locale import _miniature_rgb


class AppuisVisuels:
    def __init__(self):
        self.mobile = None
        self.temps = None
        self.impulsion = .041
        self.direction = 0
        self.maintien = 160
        self.appui = None

    def jouer(self, obs, profil):
        if len(profil.directions) != 2 or profil.directions not in (("ArrowLeft", "ArrowRight"), ("a", "d")):
            return None
        image = _miniature_rgb(obs.image, 352)
        if image is None:
            return None
        h, w = image.shape[:2]
        objets = objets_visuels(image)
        surfaces = [o for o in objets if .023 <= o.largeur <= .24 and .009 <= o.hauteur <= .075
                    and o.largeur * w >= 2.65 * o.hauteur * h and .08 < o.y < .96]
        if not 4 <= len(surfaces) <= 20 or max(o.y for o in surfaces) - min(o.y for o in surfaces) < .25:
            return None
        bords = min(o.x - o.largeur / 2 for o in surfaces) - .035, max(o.x + o.largeur / 2 for o in surfaces) + .035
        mobiles = [o for o in objets if .014 <= o.largeur <= .095 and .023 <= o.hauteur <= .145
                   and .5 <= o.largeur * w / (o.hauteur * h) <= 1.85
                   and bords[0] < o.x < bords[1] and .09 < o.y < .94]
        dt = obs.elapsed_s - self.temps if self.temps is not None else 0.
        avant = self.mobile if 0 < dt <= .48 else None
        if not mobiles:
            if avant is None:
                return None
            self.direction = 0
            return Action("wait", {"duration_ms": 100}, {"phase": "terrain_appuis_occlusion"})
        if avant:
            candidat = min(mobiles, key=lambda o: hypot(o.x - avant.x, .42 * (o.y - avant.y)))
            if abs(candidat.x - avant.x) > .12:
                return None
        elif len(mobiles) == 1:
            candidat = mobiles[0]
        else:
            return None
        self.mobile, self.temps = candidat, obs.elapsed_s
        dx = candidat.x - avant.x if avant else 0.
        dy = candidat.y - avant.y if avant else 0.
        if avant and obs.last_action.get("ok") is True and self.direction and .01 < dx * self.direction < .15:
            effet = dx * self.direction * 160 / self.maintien
            self.impulsion = .70 * self.impulsion + .30 * effet
        candidats = []
        for o in surfaces:
            niveau = o.y - candidat.y
            largeur_utile = max(.006, o.largeur * .34)
            ecart = max(0., abs(o.x - candidat.x) - largeur_utile)
            if -.16 <= niveau <= .34:
                if dy > .026 and niveau < .009:
                    continue
                if dy > .024:
                    tours = min(4., max(.6, niveau / max(dy, .031)))
                    inaccessible = max(0., ecart - self.impulsion * tours)
                    cout = niveau * .54 + ecart + 2.7 * inaccessible
                else:
                    cout = abs(niveau - .019) * .46 + ecart * .80 + max(0., niveau) * .40
                if self.appui and hypot(o.x - self.appui[0], o.y - self.appui[1]) <= .038:
                    cout -= .026
                candidats.append((cout, o))
        if not candidats:
            return None
        _, cible = min(candidats, key=lambda x: x[0])
        self.appui = cible.x, cible.y
        ecart = cible.x - candidat.x
        self.direction = int(ecart > .011) - int(ecart < -.011)
        if not self.direction:
            return Action("wait", {"duration_ms": 130}, {"phase": "terrain_appuis"})
        self.maintien = min(165, max(35, round(abs(ecart) * 160 / max(self.impulsion, .015))))
        return Action("press_key", {"key": profil.directions[int(self.direction > 0)], "hold_ms": self.maintien},
                      {"phase": "terrain_appuis"})
