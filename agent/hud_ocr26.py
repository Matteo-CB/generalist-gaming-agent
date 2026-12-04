"""Phase 26 warm lane: what the HUD says, read off the raw frame a few times a second, off the game loop.

Lines of text found by vision26 are cut from the raw frame, enlarged twice (nearest neighbour), turned dark
on light and read by the RapidOCR recognition network on the CPU when its package is installed, by digit
templates otherwise. Numbers are parsed (1.2K, $1,500, 3/5), smoothed by a median over three reads, and turned
into events (+SCORE, -LIFE). Bars and hearts without digits are followed by the area of their saturated
colours. A perceptual hash of the frame, HUD masked, tells a new screen from a ticking clock. Nothing is ever
fetched from a network, and nothing here knows a game.
"""
from __future__ import annotations

import io
import math
import os
import re
import threading
from collections import deque
from concurrent.futures import Future
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from agent.vision26 import COLS26, HUD26, ROWS26, cv2, decoder26


PERIODE26 = 1.                    # seconds between two reads of a quiet HUD
PERIODE_MIN26 = .5                # and when the HUD just changed
LIGNES26 = 14                     # lines of text read per pass at most
BAISSE26 = .20                    # drop of a bar's area that is a hit
MOTS_GAIN26 = frozenset("score points point pts coins coin gold money cash gems gem stars star kills level stage "
                        "wave depth distance items crafted".split())
MOTS_VIE26 = frozenset("lives life hp health shield shields hearts heart energy armor armour".split())
DUREE26 = re.compile(r"\b\d{1,3}:\d{2}(?::\d{2})?\b")
NOMBRE26 = re.compile(r"([$€£]\s*)?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?:\s*([KkMmBb])(?![A-Za-z]))?(?:\s*/\s*(\d+))?")
MOT26 = re.compile(r"[A-Za-z][A-Za-z']+")


# ---- numbers ----

def nombres26(texte):
    """[(label, value, maximum or None)] for every number of a line of text; clocks (MM:SS) are left out.

    The label is the words before the number ("Wood 0/3" -> ("wood", 0, 3)); K, M, B and thousands commas and
    a currency sign are understood."""
    texte = DUREE26.sub(" ", texte or "")
    # the usual confusions of a reader: O for 0 and l for 1 inside a number, a 0 glued to the word before it
    texte = re.sub(r"(?<=\d)[oO](?=\d|\b)|(?<=\d)[lI](?=\d)", lambda m: "0" if m[0] in "oO" else "1", texte)
    texte = re.sub(r"\b([A-Za-z]{3,})([oO])\b",
                   lambda m: f"{m[1]} 0" if m[1].lower() in MOTS_GAIN26 | MOTS_VIE26 else m[0], texte)
    lus, fin = [], 0
    for m in NOMBRE26.finditer(texte):
        mots = MOT26.findall(texte[fin:m.start()])
        fin = m.end()
        valeur = float(m[2].replace(",", "")+(m[3] or ""))
        valeur *= {"k": 1e3, "m": 1e6, "b": 1e9}.get((m[4] or "").lower(), 1.)
        etiquette = " ".join(w.lower() for w in mots[-2:])
        lus.append((etiquette, valeur, float(m[5]) if m[5] else None))
    return lus


# ---- readers ----

class LecteurRapid26:
    """The RapidOCR recognition network (ONNX, CPU), fed lines of text already cut out: no detection pass."""

    def __init__(self):
        import importlib.util
        import onnxruntime

        # only the recognition weights shipped inside the package are used: the package itself is not imported
        paquet = importlib.util.find_spec("rapidocr_onnxruntime")
        racine = Path(next(iter(paquet.submodule_search_locations)))
        modele = next((racine/"models").glob("*rec*.onnx"))
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(str(modele), options, providers=["CPUExecutionProvider"])
        self.entree = self.session.get_inputs()[0].name
        caracteres = self.session.get_modelmeta().custom_metadata_map["character"].splitlines()
        self.caracteres = ["", *caracteres, " "]
        self.nom = "rapidocr-onnx"

    def lire(self, lignes):
        """Grey or colour crops (dark text on light) -> [(text, confidence)]."""
        sorties = []
        for debut in range(0, len(lignes), 6):
            lot = lignes[debut:debut+6]
            largeur = max(8, max(math.ceil(48*c.shape[1]/c.shape[0]) for c in lot))
            entree = np.zeros((len(lot), 3, 48, largeur), np.float32)
            for i, c in enumerate(lot):
                if c.ndim == 2:
                    c = np.repeat(c[..., None], 3, axis=2)
                l = min(largeur, math.ceil(48*c.shape[1]/c.shape[0]))
                image = cv2.resize(c, (l, 48)) if cv2 is not None else np.asarray(
                    Image.fromarray(c).resize((l, 48), Image.Resampling.BILINEAR))
                entree[i, :, :, :l] = (image.astype(np.float32).transpose(2, 0, 1)/255.-.5)/.5
            probas = self.session.run(None, {self.entree: entree})[0]
            for ligne in probas:
                indices, scores = ligne.argmax(axis=1), ligne.max(axis=1)
                lettres, notes, avant = [], [], 0
                for k, s in zip(indices, scores):
                    if k != avant and k != 0:
                        lettres.append(self.caracteres[k])
                        notes.append(float(s))
                    avant = k
                sorties.append(("".join(lettres), float(np.mean(notes)) if notes else 0.))
        return sorties


class LecteurChiffres26:
    """Fallback without any OCR package: digits by segmentation and templates. Letters are not read, so a
    counter is named by its place on the screen instead of its label."""

    COTE26 = (14, 20)

    def __init__(self):
        self.gabarits = []
        try:
            polices = [ImageFont.load_default(size=48)]
        except TypeError:
            polices = [ImageFont.load_default()]
        for nom in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "DejaVuSansMono.ttf", "arial.ttf", "arialbd.ttf"):
            try:
                polices.append(ImageFont.truetype(nom, 48))
            except OSError:
                pass
        for police in polices:
            for chiffre in "0123456789":
                image = Image.new("L", (64, 80), 255)
                ImageDraw.Draw(image).text((8, 8), chiffre, fill=0, font=police)
                a = np.asarray(image) < 128
                ys, xs = np.nonzero(a)
                if len(xs):
                    self.gabarits.append((chiffre, self._norme(a[ys.min():ys.max()+1, xs.min():xs.max()+1])))
        self.nom = "digit-templates"

    def _norme(self, glyphe):
        image = Image.fromarray((glyphe*255).astype(np.uint8)).resize(self.COTE26, Image.Resampling.BILINEAR)
        v = np.asarray(image, np.float32).ravel()/255.
        v -= v.mean()
        return v/(np.linalg.norm(v) or 1.)

    def lire(self, lignes):
        sorties = []
        for c in lignes:
            gris = c if c.ndim == 2 else c.mean(axis=2)
            seuil = (float(gris.min())+float(gris.max()))/2
            encre = gris < seuil
            colonnes = encre.any(axis=0)
            hauteur = encre.shape[0]
            lignes_encre = np.flatnonzero(encre.any(axis=1))
            corps = (lignes_encre[-1]-lignes_encre[0]+1) if len(lignes_encre) else hauteur
            mots, mot, notes, x, n = [], [], [], 0, len(colonnes)
            while x < n:
                if not colonnes[x]:
                    x += 1
                    continue
                fin = x
                while fin < n and colonnes[fin]:
                    fin += 1
                glyphe = encre[:, x:fin]
                ys = np.flatnonzero(glyphe.any(axis=1))
                glyphe = glyphe[ys[0]:ys[-1]+1]
                if fin-x > 1.3*corps:                         # several glyphs touching: unreadable here
                    mot.append("?")
                elif glyphe.shape[0] < .45*corps:             # a dot, a comma, a dash
                    mot.append("." if ys[0] > lignes_encre[0]+.5*corps else "-")
                else:
                    v = self._norme(glyphe)
                    chiffre, note = max(((ch, float(v @ g)) for ch, g in self.gabarits), key=lambda r: r[1])
                    if note >= .62:
                        mot.append(chiffre)
                        notes.append(note)
                    else:
                        mot.append("?")
                suite = colonnes[fin:fin+max(2, round(.22*corps))]
                if fin >= n or not suite.any():               # a gap: the word ends
                    mots.append("".join(mot))
                    mot = []
                x = fin
            # a word is kept only when every glyph of it is a digit: an S is not an 8, an O is not a 0
            texte = " ".join(m if re.fullmatch(r"\d[\d.,/-]*", m) else "?" for m in mots)
            sorties.append((texte.strip(), float(np.mean(notes)) if notes and re.search(r"\d", texte) else 0.))
        return sorties


def lecteur26():
    """The best reader installed: RapidOCR's network, else the digit templates. Never a download."""
    try:
        return LecteurRapid26()
    except Exception:
        return LecteurChiffres26()


def preparer26(natif, boite):
    """A line of text cut from the raw frame: padded, enlarged twice (nearest), dark text on a light ground."""
    x0, y0, x1, y1 = boite
    h, l = natif.shape[:2]
    marge = max(2, int(.25*(y1-y0)))
    x0, y0, x1, y1 = max(0, int(x0)-marge), max(0, int(y0)-marge), min(l, int(x1)+marge), min(h, int(y1)+marge)
    if x1-x0 < 4 or y1-y0 < 4:
        return None
    zone = natif[y0:y1, x0:x1]
    gris = zone.mean(axis=2) if zone.ndim == 3 else zone
    if float(np.median(gris)) < (float(gris.min())+float(gris.max()))/2:
        zone = 255-zone                                      # light on dark -> dark on light
    return np.ascontiguousarray(np.repeat(np.repeat(zone, 2, axis=0), 2, axis=1))


def articles26(natif, region):
    """Boxes (native pixels) of the pieces of text inside a region of the raw frame: a HUD band, a bar.

    The region's own ground is its most common grey level; what differs from it is joined along the line by a
    dilation of one glyph, so a label and its number make one piece and two counters stay apart."""
    x0, y0, x1, y1 = (int(v) for v in region)
    zone = natif[y0:y1, x0:x1]
    if zone.shape[0] < 8 or zone.shape[1] < 8 or cv2 is None:
        return []
    gris = cv2.cvtColor(zone, cv2.COLOR_RGB2GRAY)
    fond = int(np.bincount(gris[::2, ::2].ravel(), minlength=256).argmax())
    masque = (cv2.absdiff(gris, np.full_like(gris, fond)) >= 48).astype(np.uint8)
    lignes = np.flatnonzero(masque.any(axis=1))
    if not len(lignes):
        return []
    bords = np.flatnonzero(np.diff(np.r_[0, masque.any(axis=1).astype(np.int8), 0]))
    corps = max(6, min(64, int(np.median(bords[1::2]-bords[::2]))))      # height of a line of glyphs
    joint = cv2.dilate(masque, np.ones((1, max(3, int(1.1*corps))), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(joint, 8, cv2.CV_32S)
    boites = []
    for bx, by, bl, bh, aire in stats[1:n]:
        if 8 <= bh <= 90 and bl >= .6*bh and aire >= 30:
            boites.append((x0+int(bx), y0+int(by), x0+int(bx+bl), y0+int(by+bh)))
    return sorted(boites, key=lambda b: (b[1]//max(1, corps), b[0]))


# ---- counters ----

class Compteur26:
    """One number of the HUD: its median over three reads, and whether it ticks by itself."""

    def __init__(self, etiquette, t):
        self.etiquette = etiquette
        self.lus = deque(maxlen=3)
        self.valeur = self.maximum = None
        self.t_vu = t
        self.changements = deque(maxlen=6)       # (t, delta, an input was held)
        self.horloge = False

    def lire(self, valeur, maximum, t, actif):
        """A new read; returns (before, after) when the stable value changed."""
        self.lus.append(valeur)
        self.t_vu, self.maximum = t, maximum
        if len(self.lus) < 2:
            if self.valeur is None and len(self.lus) == 1:
                return None
        stable = median(self.lus) if len(self.lus) == 3 else (self.lus[-1] if self.lus[-1] == self.lus[-2] else None)
        if stable is None or stable == self.valeur:
            return None
        avant, self.valeur = self.valeur, stable
        if avant is None:
            return None
        self.changements.append((t, stable-avant, actif))
        self._juger()
        return avant, stable

    def _juger(self):
        """A counter that moves by the same step at the same pace, input or not, is a clock or a passive
        income: it is shown, it is never evidence."""
        c = list(self.changements)
        if len(c) < 4:
            return
        ecarts = [b[0]-a[0] for a, b in zip(c, c[1:])]
        pas = [x[1] for x in c]
        regulier = max(ecarts) <= 1.6*max(min(ecarts), .2) and max(pas) == min(pas)
        self.horloge = regulier and not all(x[2] for x in c)


class Barres26:
    """Bars and hearts without digits: the area of the still, saturated shapes of the HUD band, by side."""

    def __init__(self):
        self.aires = {"top": deque(maxlen=8), "bottom": deque(maxlen=8)}
        self.attente = {"top": 0, "bottom": 0}

    @staticmethod
    def mesurer(pistes, boite):
        """Area of the saturated shapes that have stood still in the top and bottom bands of the game area.

        Only what has not moved for half a second counts, and only a bar (a shape three times as long as
        it is high) or a row of like icons (two or more of one kind side by side): an object of the game
        that stands or crosses there is neither, and text is read elsewhere."""
        x0, y0, x1, y1 = boite
        bande = max(1., (y1-y0)*HUD26/ROWS26)
        cotes = {"top": [], "bottom": []}
        for p in pistes:
            if p.texte or p.decor or p.immobile < 10 or p.perdu:
                continue
            if max(p.rgb)-min(p.rgb) < 90 or max(p.rgb) < 110:
                continue
            if p.y < y0+bande:
                cotes["top"].append(p)
            elif p.y > y1-bande:
                cotes["bottom"].append(p)
        aires = {}
        for nom, formes in cotes.items():
            rangs = {}
            for p in formes:
                rangs.setdefault((p.espece, round(p.y/max(p.h, 1.))), []).append(p)
            aires[nom] = sum(p.aire for p in formes if p.l >= 3*p.h or len(rangs[(p.espece, round(p.y/max(p.h, 1.)))]) >= 2)
        return aires

    def voir(self, pistes, boite):
        """Returns the sides whose bar just dropped by 20 % or more (a hit), confirmed on two reads."""
        alertes = []
        for nom, aire in self.mesurer(pistes, boite).items():
            historique = self.aires[nom]
            reference = median(historique) if len(historique) >= 3 else None
            if reference and reference >= 12 and aire <= (1-BAISSE26)*reference:
                self.attente[nom] += 1
                if self.attente[nom] >= 2:
                    alertes.append(nom)
                    historique.clear()
                    self.attente[nom] = 0
                    historique.append(aire)
                continue
            self.attente[nom] = 0
            historique.append(aire)
        return alertes


def phash26(gris, boite):
    """64-bit perceptual hash of the game area of a grey analysis frame, the HUD band flattened first."""
    x0, y0, x1, y1 = boite
    zone = gris[y0:y1, x0:x1].astype(np.float32)
    by, bx = max(1, round(zone.shape[0]*HUD26/ROWS26)), max(1, round(zone.shape[1]*HUD26/COLS26))
    coeur = zone[by:-by, bx:-bx] if zone.shape[0] > 2*by+2 and zone.shape[1] > 2*bx+2 else zone
    if cv2 is not None:
        petit = cv2.resize(coeur, (32, 32), interpolation=cv2.INTER_AREA)
        spectre = cv2.dct(petit)[:8, :8]
    else:
        petit = np.asarray(Image.fromarray(coeur.astype(np.uint8)).resize((32, 32), Image.Resampling.BOX), np.float32)
        k = np.arange(32)
        base = np.cos(np.pi*(2*k[None, :]+1)*np.arange(8)[:, None]/64.)
        spectre = base @ petit @ base.T
    bits = spectre.ravel()[1:] > np.median(spectre.ravel()[1:])
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming26(a, b):
    return bin(a ^ b).count("1")


class Nouveaute26:
    """Screens seen so far, by perceptual hash: a room entered for the first time is news, a clock is not."""

    def __init__(self, seuil=10):
        self.vus, self.seuil, self.dernier = [], seuil, None

    def voir(self, gris, boite):
        """Returns True when this frame is a screen never seen in this episode."""
        h = phash26(gris, boite)
        self.dernier = h
        if any(hamming26(h, v) <= self.seuil for v in self.vus):
            return False
        self.vus.append(h)
        if len(self.vus) > 96:
            self.vus.pop(0)
        return True


# ---- the lane ----

class Hud26:
    """Reads the HUD in a worker thread; step() only posts a frame and collects what was read."""

    def __init__(self, mapper, lecteur=None):
        self.mapper = mapper
        self.lecteur = lecteur
        self.compteurs = {}
        self.barres = Barres26()
        self.nouveaute = Nouveaute26()
        self.mots = frozenset()                  # lowercase words read at the last pass
        self.textes = []                         # [(box in native pixels, text)] of the last pass
        self.future, self.fil = None, None
        self.t_lecture, self.t_poste = -10., -10.
        self.uid = 0
        self.lectures = self.lignes_lues = self.lignes_reseau = 0
        self.cache = {}                          # (place, pixels) -> (text, confidence) of the last pass
        self.ms = deque(maxlen=64)
        self.verrou = threading.Lock()

    def reinitialiser(self):
        """A new episode: what was read belongs to another game."""
        self.uid += 1
        self.compteurs, self.mots, self.textes, self.cache = {}, frozenset(), [], {}
        self.barres, self.nouveaute = Barres26(), Nouveaute26()
        self.future = None
        self.t_lecture = self.t_poste = -10.

    def du(self, t, hud_cells, modale=False):
        """Is a read due now? Every second, twice as often when the HUD or a panel just changed."""
        if self.future is not None:
            return False
        return t-self.t_poste >= (PERIODE_MIN26 if hud_cells or modale else PERIODE26)

    def poster(self, jpeg, lignes, t, actif, regions=()):
        """Queue one read: `jpeg` the raw frame, `lignes` boxes (native pixels) of lines of text already
        found, `regions` boxes of the HUD bands and bars whose text is found on the raw frame."""
        if self.future is not None or not (lignes or regions):
            self.t_poste = t
            return False
        if self.lecteur is None:
            self.lecteur = lecteur26()
        future, uid = Future(), self.uid
        self.future, self.t_poste = future, t

        def travail():
            from time import perf_counter
            debut = perf_counter()
            try:
                natif = decoder26(jpeg, 1)
                coupes, boites = [], []
                dedans = lambda a, b: a[0] >= b[0]-4 and a[1] >= b[1]-4 and a[2] <= b[2]+4 and a[3] <= b[3]+4
                trouvees = []
                for region in regions:
                    for b in articles26(natif, region):
                        if not any(dedans(b, autre) or dedans(autre, b) for autre in trouvees):
                            trouvees.append(b)
                reste = [l for l in lignes if not any(dedans(l, r) for r in regions)]
                connus, nouveau = self.cache, {}
                resultat, a_lire = [], []
                for boite in (trouvees+reste)[:LIGNES26]:
                    coupe = preparer26(natif, boite)
                    if coupe is None:
                        continue
                    cle = (tuple(int(v)//8 for v in boite), hash(coupe[::4, ::4].tobytes()))
                    if cle in connus:                         # the same pixels at the same place: same text
                        nouveau[cle] = connus[cle]
                        resultat.append((boite, *connus[cle]))
                    else:
                        a_lire.append((cle, boite, coupe))
                lus = self.lecteur.lire([c for _, _, c in a_lire]) if a_lire else []
                for (cle, boite, _), (texte, note) in zip(a_lire, lus):
                    nouveau[cle] = (texte, note)
                    resultat.append((boite, texte, note))
                self.cache = nouveau
                lues = len(a_lire)
            except Exception:
                resultat, lues = None, 0
            future.set_result((uid, t, actif, resultat, (perf_counter()-debut)*1000, lues))

        self.fil = threading.Thread(target=travail, daemon=True)
        self.fil.start()
        return True

    def recevoir(self):
        """Events since the last call: [("+SCORE" | "-LIFE" | "CHANGE", label, before, after)]."""
        future = self.future
        if future is None or not future.done():
            return []
        self.future = None
        uid, t, actif, resultat, ms, lues = future.result()
        if uid != self.uid or resultat is None:
            return []
        self.ms.append(ms)
        self.lectures += 1
        self.lignes_reseau += lues
        self.t_lecture = t
        evenements, mots, textes, vus = [], set(), [], set()
        for boite, texte, note in resultat:
            if note < .5 or not texte.strip():
                continue
            self.lignes_lues += 1
            textes.append((boite, texte))
            mots.update(w.lower() for w in MOT26.findall(texte))
            place = self.mapper.natif_vers_grille((boite[0]+boite[2])/2, (boite[1]+boite[3])/2)
            for rang, (etiquette, valeur, maximum) in enumerate(nombres26(texte)):
                cle = etiquette or f"counter@{place[0]//100},{place[1]//100}"+(f"#{rang}" if rang else "")
                if cle in vus:
                    continue
                vus.add(cle)
                compteur = self.compteurs.get(cle)
                if compteur is None:
                    if len(self.compteurs) >= 16:
                        continue
                    compteur = self.compteurs[cle] = Compteur26(cle, t)
                change = compteur.lire(valeur, maximum, t, actif)
                if change is None or compteur.horloge:
                    continue
                avant, apres = change
                noms = set(cle.split())
                if noms & MOTS_VIE26:
                    evenements.append(("-LIFE" if apres < avant else "+LIFE", cle, avant, apres))
                elif noms & MOTS_GAIN26 and apres > avant:
                    evenements.append(("+SCORE", cle, avant, apres))
                else:
                    evenements.append(("CHANGE", cle, avant, apres))
        self.mots, self.textes = frozenset(mots), textes
        for cle in [c for c, v in self.compteurs.items() if t-v.t_vu > 12.]:
            del self.compteurs[cle]
        return evenements

    def texte(self):
        """The measured HUD as one line: "score 120 | wood 0/3 | lives 2"."""
        parties = []
        for cle, c in self.compteurs.items():
            if c.valeur is None:
                continue
            valeur = int(c.valeur) if float(c.valeur).is_integer() else round(c.valeur, 2)
            parties.append(f"{cle} {valeur}"+(f"/{int(c.maximum)}" if c.maximum else ""))
        return " | ".join(parties)[:160]

    def inventaire(self):
        """What the HUD holds now, as a comparable value: a change means clicked marks may work again."""
        return tuple(sorted((cle, c.valeur) for cle, c in self.compteurs.items() if c.valeur is not None
                            and not c.horloge))

    def score(self):
        """The value of the counter that looks like the score, or None."""
        for cle, c in self.compteurs.items():
            if c.valeur is not None and set(cle.split()) & MOTS_GAIN26 and not c.horloge:
                return c.valeur
        return None

    def fermer(self, delai=3.):
        if self.fil is not None:
            self.fil.join(delai)
