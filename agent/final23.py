"""Final Phase 23 arm, with input-specific prompts and bounded local recovery."""

from functools import lru_cache
import io
from statistics import median

from PIL import Image, ImageDraw

from agent.memoire22 import commande_test22
from agent.perception22 import viseur22
from agent.phase21 import COTE21, ROGNER_MARGE21, ROGNER_MIN21, Cadre21, ecrire21, lire21
from agent.phase22 import COTE_VIF22, INTERDITES_TEST22
from agent.phase23 import ACTEUR23, AgentPhase23, Suivi23, _pointeur23


@lru_cache(maxsize=6)
def quadrillage_final23(taille):
    """Reuse the translucent grid rather than rasterizing labels on each frame."""
    largeur, hauteur = taille
    calque = Image.new("RGBA", taille)
    dessin = ImageDraw.Draw(calque)
    for valeur in range(100, 1000, 100):
        x, y = round(valeur*(largeur-1)/999), round(valeur*(hauteur-1)/999)
        dessin.line((x, 0, x, hauteur-1), fill=(215, 222, 230, 34))
        dessin.line((0, y, largeur-1, y), fill=(215, 222, 230, 34))
        for point in ((x+1, 0), (1, y+1)):
            dessin.text(point, str(valeur), fill=(245, 245, 245, 220), stroke_width=1,
                        stroke_fill=(10, 10, 10, 215))
    return calque, calque.getchannel("A")


class CadreFinal23(Cadre21):
    def __init__(self):
        super().__init__()
        self.taille_pleine = None

    def voir(self, image, largeur, hauteur):
        if image.size == self.taille_pleine:
            # The union only grows. For this viewport it cannot become a valid crop again.
            self.image = self.ecran = None
            return
        if self.taille_pleine is not None:
            self.union, self.taille_pleine = None, None
        super().voir(image, largeur, hauteur)
        if self.union is not None and not self.plein and self.image is None:
            l, h = image.size
            x0, y0, x1, y1 = self.union
            l_jeu = min(l, x1+ROGNER_MARGE21*l)-max(0., x0-ROGNER_MARGE21*l)
            h_jeu = min(h, y1+ROGNER_MARGE21*h)-max(0., y0-ROGNER_MARGE21*h)
            if l_jeu*h_jeu > (1-ROGNER_MIN21)*l*h:
                self.taille_pleine = image.size


class SuiviFinal23(Suivi23):
    """A direction is reported only if several observations of that key agree in time."""

    def __init__(self):
        super().__init__()
        self.sens_tour = {}

    def voir(self, scene, touches, t):
        self.sens_tour.clear()
        super().voir(scene, touches, t)

    def _sens(self, piste):
        identite = id(piste)
        if identite not in self.sens_tour:
            sens = super()._sens(piste)
            solides = {}
            for touche, (dx, dy, n) in sens.items():
                observations = piste["pas"].get((touche,), ())
                accords = sum(ax*dx+ay*dy >= .007 for ax, ay in observations)
                conflits = sum(ax*dx+ay*dy <= -.007 for ax, ay in observations)
                if accords >= 4 and accords >= 3*conflits:
                    solides[touche] = (dx, dy, n)
            self.sens_tour[identite] = solides
        return self.sens_tour[identite]

    def ecran(self):
        super().ecran()
        self.sens_tour.clear()


REGLES_CLAVIER_FINAL23 = (
    "Play the browser game from the screenshots, its brief and the playbook. Only keyboard input is available. "
    "Syntax: tap KEY [N] (N distinct presses), hold KEY[+KEY] [MS] (keys held together), wait MS. "
    "Separate steps with semicolons. For a grid, tap for a single step and inspect the new position. "
    "For timed play keep the inputs going. Combine simultaneous movement and ability keys with +, "
    "or use short steps when their order matters. Escape a title or game-over screen with its named start key. "
    "PROVEN is score evidence, not an instruction to repeat forever. Treat observed control effects as hints. "
    "If TEST is shown and safe, run its exact command once. Use the requested short output format."
)
REGLES_SOURIS_FINAL23 = ACTEUR23.replace(
    "Click exactly on the centre of the buttons and targets you see.",
    "Click the centre of a visible target. Hover and a named interaction key can be used together. "
    "On screens with choices or construction, first check prerequisites such as location or resources."
)


class AgentPhase23Final(AgentPhase23):
    def _nouvelle(self):
        super()._nouvelle()
        self.cadre = CadreFinal23()
        self.suivi = SuiviFinal23()
        self.recuperations_final23 = 0

    def _fin_de_vie(self, *args, **kwargs):
        ancien = self.suivi
        super()._fin_de_vie(*args, **kwargs)
        if self.suivi is not ancien:
            self.suivi = SuiviFinal23()

    def _vues23(self, image, info, t, autonome):
        actif = not self._inactif22()
        age = None
        vues = []
        # Preserve text and small targets in static interfaces. The second view earns its CPU cost in motion.
        if (self.deux_vues and actif and autonome and
                self.latences_acteur22 and median(self.latences_acteur22) <= 340.):
            candidats = [(t-quand, jpeg) for quand, jpeg in self.images
                         if .30 <= t-quand <= 1.05 and quand >= max(self.rupture_t, self.mort_t)]
            if candidats:
                age, jpeg = min(candidats, key=lambda item: abs(item[0]-.5))
                with Image.open(io.BytesIO(jpeg)) as source:
                    if not self.cadre.image:
                        ratio = 256/max(source.size)
                        source.draft("RGB", tuple(max(1, round(d*ratio)) for d in source.size))
                    vues.append(self._vue(source if source.mode=="RGB" else source.convert("RGB"), 256, grille=False))
                    vues[-1].load()
        self.statistiques["deux_vues22"] += age is not None
        self.dt_vues22.append(round(age, 3) if age is not None else None)
        cote = COTE_VIF22 if actif and (autonome or self.scene.bouge) else COTE21
        vue = self._vue(image, cote, grille=False)
        cible = self._cible22(info, image, t) if self.avec_souris else None
        if self.avec_souris:
            calque, alpha = quadrillage_final23(vue.size)
            vue = vue.copy()
            vue.paste(calque, mask=alpha)
        vues.append(viseur22(vue, cible) if cible else vue)
        return vues, cible

    def _bloque_final23(self):
        if self._inactif22() or self.scene.camera or self.suivi.contact(self.dernier_t) is not None:
            return ""
        courants = [e for e in self.journal if e["mode"]=="acteur" and e["ops"] and
                    e["cle"] == self.cle_vue and e["change"] is not None and not e.get("inactif23")]
        if len(courants) < 3 or self.scene.delta >= .004:
            return ""
        dernieres = courants[-3:]
        if any(e["change"] >= .002 or e.get("score_delta") for e in dernieres):
            return ""
        # A local observation is about a program in a position, not a blacklist of keys.
        signature = commande_test22(dernieres[-1]["cmd"])
        return dernieres[-1]["cmd"] if sum(commande_test22(e["cmd"])==signature for e in dernieres) >= 2 else ""

    def _demander(self, systeme, images, texte, jetons, *, ligne, temperature=0.):
        if not ligne or not isinstance(texte, tuple):
            return super()._demander(systeme, images, texte, jetons, ligne=ligne, temperature=temperature)
        fixe, memoire, dyn = texte
        systeme = (REGLES_SOURIS_FINAL23 if self.avec_souris else REGLES_CLAVIER_FINAL23)+"\n\n"+fixe
        bloque = self._bloque_final23()
        if bloque:
            dyn = dyn.removesuffix("Your commands:") + (
                f"LOCAL BLOCK: {bloque[:60]} stayed in place here. Try a short step in another available direction "
                "or the specific interaction key from the brief. Reassess after one step.\nYour commands:"
            )
        elif (not self._inactif22() and not self.scene.camera and not self.suivi.controles() and
              self.jeu_t is not None and 2. <= self.dernier_t-self.jeu_t <= 20.):
            dyn = dyn.removesuffix("Your commands:") + (
                "Control check: if your move did not help, test a different named key briefly and watch for its effect.\n"
                "Your commands:"
            )
        return super()._demander(systeme, images, ("", memoire, dyn), jetons,
                                  ligne=ligne, temperature=temperature)

    def _acteur22(self, image, info, t, refus, cle, vif):
        bloque = self._bloque_final23()
        reponse = super()._acteur22(image, info, t, refus, cle, vif)
        if not bloque or not reponse or commande_test22(reponse) != commande_test22(bloque):
            return reponse
        options = [*self.directions, *self.touches_brief]
        deja = {k for e in list(self.journal)[-3:] for op in e["prog"] for k in op.touches}
        options = [k for k in dict.fromkeys(options) if k not in deja and k not in self.risques22
                   and k.casefold() not in INTERDITES_TEST22]
        if options and not any(_pointeur23(o) for o in lire21(bloque)):
            self.recuperations_final23 += 1
            return ecrire21(lire21(f"tap {options[0]}"))
        return reponse

    def _noter22(self, texte, t, quand, cle, *, autopsie=False):
        if (not autopsie and self.menu is None and not self.en_game_over and self.jeu_t is not None and
                self.preuve_jeu_t22 >= quand and t-self.preuve_jeu_t22 <= 1. and self.scene.bouge):
            texte = "\n".join(l for l in texte.splitlines()
                              if not (l.partition(":")[0].strip().upper()=="STATE"
                                      and l.partition(":")[2].strip().casefold()=="menu"))
        super()._noter22(texte, t, quand, cle, autopsie=autopsie)

    def bilan22(self, t=None):
        return {**super().bilan22(t), "recuperations_locales":self.recuperations_final23}
