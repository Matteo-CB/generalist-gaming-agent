"""Phase 26B: the Phase 26A agent with exact solvers in front of the model.

Five tiers decide who plays a decision, highest first:
  P1  urgency and the interrupt guard (menu, game over, a danger about to touch): Phase 26A's own;
  P2  a transaction already seen to pay, ready to be made again;
  P3  a verified walk on a tile world (no request to the model while a safe path exists);
  P4  a tool the session validated (a simulator that predicts the board, a cached script);
  P5  the model and its servo verbs.
A tier keeps the hand for one second after it last played (P1 excepted), so that two of them never
alternate decision after decision. Nothing of Phase 26A is edited: this class extends it.
"""
from collections import Counter, deque
import re
import threading

import numpy as np

from agent.controle26 import AXES26, Ordre26, lire26
from agent.grille26 import CALME_SALLE26B, VERROU26B, Monde26b, Salles26b, deplacement26b
from agent.hud_ocr26 import MOTS_GAIN26, MOTS_VIE26, phash26
from agent.phase21 import Op21, ecrire21
from agent.phase26 import AgentPhase26
from agent.repl26 import (Archive26b, Bac26b, CausalRuleTable, Chien26b, Cwm26b, EconomicGraph, Economie26b,
                          EpisodeState, Garde26b, GoExploreArchive, GridWorldState, Horizon26b, MotTrackBuffer,
                          OutilsSession26b, RewardNormalizer, Tampon26b, Telemetrie26b, UnCoup26b, valider_ast26b)

SONDES_GRILLE26B = 8             # key presses a tile world may spend finding who the player is
GLISSES26B = 2                   # key presses that slid something instead of jumping it: not a tile game
HYSTERESE26B = 1.                # seconds a tier keeps the hand after it last played
ARC26B = .12                     # seconds after the last vertical motion during which the player is airborne
RETOURS26B = 3                   # walks back to where a recipe worked, per recipe
USE26B = "; USE 1 #3 presses key 1 with the mouse on mark [3] (to make or buy at a slot)"
OUTIL26B = ("\nYou may add one line 'TOOL: <python expression>' giving the command to play as text, computed "
            "from find_entities(kind, color), grid_bfs(start, goal), simulate_push(player, boxes, move), "
            "rank_upgrades(time_left), contact_history(n), room_graph(); and, for a board with no player, one "
            "line 'SIM: <python expression>' giving the next board from `state` (rows of numbers) and `action` "
            "(a key name).")
FERMER26B = frozenset(("close", "back", "done", "exit", "resume", "continue", "ok", "x"))
PALIERS26B = ("P1", "P2", "P3", "P4", "P5")
REPETE26B = 3                    # repeats of one command with one result (the fourth send) before it is refused
BAN26B = 6.                      # seconds a refused command stays refused before one new try
CALME_LIBRE26B = .12             # share of moving cells under which a room walked freely is a still picture
RAPIDES26B = 4                   # steps in a row answered at once before a step is judged on its first frame
COTES26B = {(0, -1): "left", (0, 1): "right", (-1, 0): "up", (1, 0): "down"}
LIGNE_OUTIL26B = re.compile(r"^\s*(TOOL|SIM)\s*:\s*(.+)$", re.M)


class Mandataire26b:
    """Stands between the agent and the model's client. It does not call the model for the actor while the
    strategist's request runs and a servo verb is flying (two requests at once slow each other down, and the
    verb needs no reply to keep steering); it rewrites the USE verb into the pointer and key it stands for.
    It writes nothing of the agent's state: what it keeps is read by step()."""

    def __init__(self, client, agent):
        self.client, self.agent = client, agent
        self.coach = 0
        self.compte = Counter()
        self.dernier_coach, self.coach_n = "", 0

    def __getattr__(self, nom):
        return getattr(self.client, nom)

    def demander(self, messages, role, t, **options):
        if role == "coach":
            self.coach += 1
            try:
                reponse = self.client.demander(messages, role, t, **options)
                if reponse and reponse[0]:
                    self.dernier_coach, self.coach_n = reponse[0], self.coach_n+1
                return reponse
            finally:
                self.coach -= 1
        if role == "actor":
            ordre = self.agent.pilote.ordre if self.agent.pilote.actif else None
            if self.coach and ordre is not None and self.agent.temps_reel_vu:
                self.compte["acteur_epargnes"] += 1
                return ordre.texte, False, (None, None)
            self.compte["chevauchements"] += int(bool(self.coach))
        reponse = self.client.demander(messages, role, t, **options)
        if role == "actor" and reponse and reponse[0]:
            return (self.agent.traduire26b(reponse[0]), *reponse[1:])
        return reponse


class AgentPhase26B(AgentPhase26):
    def __init__(self, client=None, *, macros26=True, outils26b=False):
        super().__init__(client, macros26=macros26)
        self.client = Mandataire26b(self.client, self)
        self.outils26b = bool(outils26b)
        self.bac = Bac26b() if self.outils26b else None
        self.outils = OutilsSession26b(self.bac) if self.outils26b else None
        self.tampon = None
        self.temps_reel_vu = False
        self.normaliseur = RewardNormalizer()
        if self.bac is not None:                             # started off the hot lane, once for the session
            threading.Thread(target=self.bac.demarrer, daemon=True).start()

    # ---- episodes ----
    def reset_episode(self, info, image):
        super().reset_episode(info, image)
        self.monde = Monde26b(self.vision.mapper.reduction)
        self.grille_refusee = False                          # proven not to be a tile game
        self.glisses = self.sauts = 0
        self.jeu_continu = False                             # the player was seen to glide or to fall
        self.gris_avant = None
        self.plan_grille = False                             # the step in flight was planned on the tile world
        self.marche = deque()                                # steps of the tile walk still to play
        self.pas_grille = False
        self.rapides, self.vif_t = 0, -10.                   # steps answered at once; last verdict on one frame
        self.palier, self.palier_t = "P5", -10.
        self.paliers = Counter()                             # decisions played by each tier
        self.lu_t = -10.
        self.economie, self.garde = Economie26b(), Garde26b()
        self.version_inv, self.eco_lecture_t, self.transaction_t, self.hud_depuis = 0, -10., -10., 0
        self.retours = Counter()
        self.archive, self.chien, self.horizon = Archive26b(), Chien26b(), Horizon26b()
        self.archive_t, self.score_vu = -10., None
        if self.tampon is None:
            self.tampon = Tampon26b()
        self.telemetrie = Telemetrie26b(self.tampon)
        self.cwm, self.uncoup = Cwm26b(), UnCoup26b()
        self.plateau_avant = self.sim_code = None
        self.sim_rustine = False
        self.coach_lu = self.client.coach_n
        self.tenues, self.reste = (), 0.
        self.arc_t = -10.
        self.modale = self.ecran_avant = None                # (signature of the screen before, time it opened)
        self.echap_inutile = False
        self.evenement_t = -10.
        self.salle_vue = None
        self.carte = Salles26b(accord=.85)                   # rooms of a game where the player walks freely
        self.cote, self.cote_t, self.salle_libre = None, -10., None
        self.avatar_vu = None                                # (x, y) shares of the picture, time, track
        self.temps_reel_vu = False
        self.bannies, self.steriles, self.ban_t = {}, set(), -10.    # commands refused, their sterile log lines
        self.explores, self.explorations = deque(maxlen=8), 0

    def _configurer(self, info):
        super()._configurer(info)
        if self.avec_souris and self.macros26:
            self.fixe = self.fixe.replace("CLICK #3 clicks mark [3]", "CLICK #3 clicks mark [3]"+USE26B, 1)
        if self.outils26b:
            self.fixe_stratege += OUTIL26B

    def traduire26b(self, texte):
        """USE key #k -> the raw commands that point at mark k and press the key (called by the worker)."""
        def remplacer(m):
            cible = self.marques.get(int(m[2]))
            return f"aim {cible[0][0]} {cible[0][1]}; tap {m[1]}" if cible else ""
        return re.sub(r"\bUSE\s+(\w+)\s+#\s*(\d{1,2})", remplacer, texte, flags=re.I)

    # ---- who plays ----
    def _prendre(self, palier, t):
        """A tier asks for the hand. A lower tier waits one second after a higher one last played."""
        rang = PALIERS26B.index
        if self.palier != "P1" and rang(palier) > rang(self.palier) and t-self.palier_t < HYSTERESE26B:
            self._compter("paliers_retenus")
            return False
        if palier != self.palier:
            self._compter("palier_"+palier)
        self.palier, self.palier_t = palier, t
        return True

    def _decider(self, obs):
        self.tenues = tuple((getattr(obs, "held", None) or {}).get("keys") or ())
        self.reste = max(0., float(getattr(obs, "program_left_s", 0.) or 0.))
        action = super()._decider(obs)
        t = float(getattr(obs, "elapsed_s", 0.) or 0.)
        role = action.meta.get("phase26")
        if role in ("release_all", "erreur") or self.etat != "playing":
            self.palier, self.palier_t = "P1", t
        self.paliers[self.palier if role not in ("pipeline", "attente") else "repos"] += 1
        self._telemetrer(t, action)
        return action

    # ---- perception: what proves a game runs in real time, where the player is in its jump ----
    def _percevoir(self, obs, t, frame):
        retour = super()._percevoir(obs, t, frame)
        if self.monde.look_joueur is not None and (self.plan_grille or self.marche):
            self.suite_mobile = 0                            # the motion seen is the walk's own steps, one after
        gravite = self.vision.gravite.g                      # the other: not a game that runs by itself
        essayee = (self.monde.trame is None or self.grille_refusee or self.monde.sondes >= SONDES_GRILLE26B
                   or (self.jeu_t is not None and t-self.jeu_t >= 4.))
        if self.monde.look_joueur is None and essayee and (self.causal.jugement is not None or gravite):
            if not self.jeu_continu:                         # a player that glides under held keys, or that
                self._compter("temps_reel_par_controle")     # falls, plays in real time whatever stands still:
            self.jeu_continu = True                          # proven once, it holds for the whole game
        if self.jeu_continu and self.etat == "playing" and self.monde.look_joueur is None:
            self.continu_jusque = t+12.
        avatar = self.vision.piste(self.causal.avatar) if self.causal.avatar is not None else None
        self._noter_arc(t, avatar)
        self.temps_reel_vu = self._temps_reel(t)
        self._cartographier(t, avatar)
        return retour

    def _vignette(self, boite):
        """Labels of the picture, 12 by 8, coarse colours; what moves reads 0."""
        x0, y0, x1, y1 = boite
        h, l = ((y1-y0)//8)*8, ((x1-x0)//12)*12
        zone = self.vision.rgb[y0:y0+h, x0:x0+l].reshape(8, h//8, 12, l//12, 3).mean(axis=(1, 3)).astype(np.int32)
        labels = (zone[..., 0]//64)*16+(zone[..., 1]//64)*4+zone[..., 2]//64+1
        for p in self.vision.suivi.pistes:
            if p.perdu == 0 and not p.decor and (p.vitesse >= 8. or p.id == self.causal.avatar):
                r, c = int((p.y-y0)*8/max(1, h)), int((p.x-x0)*12/max(1, l))
                if 0 <= r < 8 and 0 <= c < 12:
                    labels[r, c] = 0
        return labels.ravel()

    def _cartographier(self, t, avatar):
        """Room-hash SLAM where the player walks freely: which room this is, which sides led where.

        A room is a still picture; leaving it by a side lands one step that way on the map, so that rooms
        that look alike stay apart and a room seen again is known again."""
        if self.etat != "playing" or self.monde.look_joueur is not None or self.vision.rgb is None:
            return
        boite = self.vision.mapper.roi_analyse()
        x0, y0, x1, y1 = boite
        if x1-x0 < 48 or y1-y0 < 32:
            return
        passe = None
        if avatar is not None and avatar.perdu == 0:
            fx, fy = (avatar.x-x0)/(x1-x0), (avatar.y-y0)/(y1-y0)
            vu, self.avatar_vu = self.avatar_vu, (fx, fy, t, avatar.id)
            # gone by a side and back on the opposite one at once, or lost there and found there: the player
            # walked through an opening into the next room, whatever the two rooms look like
            if vu is not None and self.cote is not None and t-vu[2] <= (.45 if vu[3] == avatar.id else 4.):
                dr, dc = self.cote
                avant, apres = (vu[1], fy) if dr else (vu[0], fx)
                if (dr+dc > 0 and avant >= .8 and apres <= .3) or (dr+dc < 0 and avant <= .2 and apres >= .7):
                    passe = ("side", dr, dc)
                    self._compter("cotes_traverses")
            distance, sens = min(((fx, (0, -1)), (1-fx, (0, 1)), (fy, (-1, 0)), (1-fy, (1, 0))))
            if distance <= .15 and passe is None:
                if self.cote == sens and self.causal.bloque >= 12 and self.salle_libre is not None:
                    self.carte.verrouiller(self.salle_libre, ("side", *sens))    # pushed against it: no way out
                self.cote, self.cote_t = sens, t
        part = float(self.vision.cellules.mean())            # things that move in a room do not make it another
        part = 1. if self.vision.scene.rupture or passe else 0. if part <= CALME_LIBRE26B else part
        sortie = passe or (("side", *self.cote) if self.cote is not None and t-self.cote_t <= 1. else None)
        if passe:
            self.cote = None
        calme = part <= CALME_SALLE26B
        salle = self.carte.voir(self._vignette(boite) if calme else np.zeros(96, np.int32), part, sortie,
                                fin=self.fin_vie)
        if salle is not None and salle != self.salle_libre:
            if self.salle_libre is not None:
                self.evenement_t = t
                self._compter("salles_libres")
            self.salle_libre = salle

    def _horizontale(self, touche):
        w = self.causal.W.get(touche)
        if w is not None and abs(w[0])+abs(w[1]) > 0:
            return abs(w[0]) > abs(w[1])
        return bool(AXES26.get(touche, (0, 0))[0])

    def _noter_arc(self, t, avatar):
        """In the air: falling faster than one frame of gravity when it is measured; else moving up or down
        at speed while no key that moves the player up or down is held."""
        if avatar is None or avatar.perdu:
            return
        gravite = self.vision.gravite.g
        if gravite:
            en_l_air = abs(avatar.vy) > .06*gravite
        else:
            en_l_air = self.jeu_continu and abs(avatar.vy) > 45. and not any(self._verticale(k) for k in self.tenues)
        if en_l_air:
            self.arc_t = t

    def _verticale(self, touche):
        w = self.causal.W.get(touche)
        if w is not None and abs(w[0])+abs(w[1]) > 0:
            return abs(w[1]) > abs(w[0])
        return bool(AXES26.get(touche, (0, 0))[1])

    def _en_arc(self, t):
        return t-self.arc_t <= ARC26B

    def _sequence(self, etapes, role, commande):
        """Ballistic guard: in the air, a servo verb may not drop the horizontal key the jump was started
        with; the arc is flown to its end, then the verb steers again."""
        t = self.dernier_t or 0.
        if role == "verbe" and self._en_arc(t):
            lances = [k for k in self.tenues if self._horizontale(k)]
            if lances:
                for etape in etapes:
                    if not any(self._horizontale(k) for k in etape["keys"]):
                        etape["keys"] = [*etape["keys"], *lances]
                        self._compter("arcs_proteges")
        return super()._sequence(etapes, role, commande)

    def _garder_arc(self, ops, t):
        """The same for raw commands: a tap or a wait sent in mid-air keeps the run key down."""
        if not self._en_arc(t) or self.causal.anormales():
            return ops
        lances = tuple(k for k in self.tenues if self._horizontale(k))
        if not lances or any(o.xy or o.boutons for o in ops):
            return ops
        suite, ecoule = [], 0
        for op in ops:
            if ecoule < 600 and op.nom in ("appui", "tenir", "attendre") and not any(
                    self._horizontale(k) for k in op.touches):
                ms = op.ms if op.ms is not None else 150
                suite.append(Op21("tenir", touches=tuple(dict.fromkeys((*lances, *op.touches))), ms=ms))
                self._compter("arcs_proteges")
            else:
                suite.append(op)
            ecoule += op.ms or 150
        return suite

    # ---- the strategist: on events only once the game runs in real time ----
    def _stratege(self, jpeg, t):
        if self.etat == "playing" and self._temps_reel(t) and self.coach.future is None:
            evenement = t-self.evenement_t <= 1.5 and t-self.coach_t >= 10.
            permis = bool(self.autopsie) or self.coach_t < 0 or evenement or t-max(self.gain_t, self.nouveau_t) >= 15.
            if not permis or (self.job.future is not None and not self.pilote.actif):
                garde = self.autopsie, self.coach_t, self.prochain_blocage
                self.autopsie, self.coach_t, self.prochain_blocage = (), t, t+1.     # nothing to launch now
                try:
                    super()._stratege(jpeg, t)               # replies that came back are still read
                finally:
                    self.autopsie, self.coach_t, self.prochain_blocage = garde
                self._compter("stratege_retenu", int(permis))
                return
            if evenement and not self.autopsie:
                self.coach_t = t-50.                         # a new room, a new counter: a short review
        super()._stratege(jpeg, t)
        if self.outils26b and self.client.coach_n != self.coach_lu:
            self.coach_lu = self.client.coach_n
            self._lire_outils(t, self.client.dernier_coach)

    def _lire_outils(self, t, sortie):
        """TOOL and SIM lines of the strategist's last reply, checked before anything runs."""
        for cle, texte in LIGNE_OUTIL26B.findall(sortie or ""):
            try:
                code = ("def simulate(state, action):\n    return "+texte) if cle == "SIM" else "result = "+texte
                valider_ast26b(code)
            except ValueError:
                self._compter("outils_refuses")
                continue
            if cle == "SIM":
                self._proposer_sim(code)
            elif not self._temps_reel(t):
                resultat = self.outils.apprendre(self._cle_outil(), code, self._etat_outils(t))
                self._compter("outils_appris", int(resultat is not None))

    # ---- P2: transactions ----
    def _instantane(self):
        """Counters a transaction may move: not the clocks, not the lives (losing one is no price paid)."""
        return {cle: c.valeur for cle, c in self.hud.compteurs.items() if c.valeur is not None and not c.horloge
                and not set(cle.split()) & MOTS_VIE26}

    def _lieu(self):
        avatar = self.vision.piste(self.causal.avatar) if self.causal.avatar is not None else None
        return self.vision.mapper.analyse_vers_grille(avatar.x, avatar.y) if avatar is not None else None

    def _signature_transaction(self, ops):
        """What a program does that may be a transaction: a click, or a key pressed with the mouse on a slot."""
        clic = next((o for o in ops if o.nom in ("clic", "viser") and o.xy), None)
        if clic is None or (clic.nom == "viser" and not any(o.nom == "appui" for o in ops)):
            return None
        x, y = clic.xy
        proche = min(self.marques.values(), key=lambda m: abs(m[0][0]-x)+abs(m[0][1]-y), default=None)
        lieu = proche[1] if proche is not None and abs(proche[0][0]-x)+abs(proche[0][1]-y) <= 30 else (
            "xy", x//25, y//25)
        touches = tuple(k for o in ops if o.nom == "appui" for k in o.touches) if clic.nom == "viser" else ()
        return (lieu, touches)

    def _envoyer_brut(self, ops, obs, t, role):
        ops = self._garder_arc(ops, t)
        action = super()._envoyer_brut(ops, obs, t, role)
        if self.pas_grille:                                  # a step of the tile walk: one line of log for all
            self.pas_grille = False
            self.entree["cmd"], self.entree["genre"] = "tile walk", "route"
            action.meta.update(phase26="route", commande26="tap "+ops[0].touches[0])
            self._compter("routes_pas")
            return action
        signature = self._signature_transaction(ops)
        if signature is not None and self.etat == "playing":
            self.garde.ouvrir(signature, self._instantane(), t, self._lieu())
            self.hud_depuis, self.transaction_t = 0, t
            self.ecran_avant = self._signature()
        return action

    def _lire_hud(self, obs, t, jeu, hud, rupture, actif):
        gain, inventaire, vie = self.gain_t, self.inventaire, self.vie_t
        super()._lire_hud(obs, t, jeu, hud, rupture, actif)
        if self.gain_t != gain:
            self.monde.gain(t)
        if self.vie_t != vie:
            self.monde.blesser(t)
        if self.inventaire != inventaire:
            self.monde.porter()
            self.carte.rouvrir()
            self.version_inv += 1
            self.evenement_t = t
        if self.hud.t_lecture != self.eco_lecture_t:         # one entry per read: two reads confirm a value
            self.eco_lecture_t = self.hud.t_lecture
            if self.economie.revenu is None:
                self.economie.revenu = next((cle for cle, c in self.hud.compteurs.items()
                                             if set(cle.split()) & MOTS_GAIN26 and not c.horloge), None)
            self.economie.lire({cle: (c.valeur, c.maximum) for cle, c in self.hud.compteurs.items()
                                if c.valeur is not None and not c.horloge}, self.hud.t_lecture)
            self.economie.mesurer(t)
        self.hud_depuis = max(self.hud_depuis, hud)
        ouverte = self.garde.ouverte
        # counters are read about once a second: the verdict on the screen comes at 250 ms, the recipe with
        # the first read made after the click
        if ouverte is not None and t-ouverte[2] >= .25:
            effet = bool(self.cellules_depuis or self.hud_depuis or rupture)
            if not effet or self.hud.t_lecture >= ouverte[2]+.25 or t-ouverte[2] >= 2.5:
                verdict = self.garde.juger(self._instantane(), effet, t, self.version_inv, self.economie)
                if verdict is not None:
                    self._compter("transactions_"+verdict[0])
                    self._compter("recettes_apprises", int(verdict[1] is not None and verdict[1].n == 1))
                    if verdict[0] == "effet" and self.cellules_depuis > 250 and self.ecran_avant is not None:
                        self.modale = (self.ecran_avant, t)

    def _marque(self, lieu):
        """Where to click for a recipe's place, if it is still on screen."""
        if lieu[0] == "xy":
            return lieu[1]*25+12, lieu[2]*25+12
        visibles = {signature: xy for _, _, xy, signature in self.vision.marques(self.mortes)}
        return visibles.get(lieu)

    def _palier_transaction(self, t):
        """P2: a recipe seen to work, whose ingredients are read twice, that pays back in the time left."""
        if (not self.avec_souris or self.etat != "playing" or self.garde.ouverte is not None or self.reseau
                or t-self.transaction_t < 1.2 or not self.economie.recettes):
            return False
        reste = self.horizon.duree-t
        for signature, recette in self.economie.recettes.items():
            lieu, touches = signature
            if self.garde.morte(signature, self.version_inv) or not self.economie.pret(signature):
                continue
            if not self.economie.rentable(signature, reste):
                self._compter("achats_coupes")
                continue
            ici = self._lieu()
            if recette.lieu is not None and ici is not None and abs(ici[0]-recette.lieu[0])+abs(
                    ici[1]-recette.lieu[1]) > 80:            # it worked from another place: walk there first
                if self.pilote.actif and self.pilote.ordre.mouvement == ("goto", tuple(recette.lieu)):
                    return True
                if self.retours[signature] >= RETOURS26B or not self._prendre("P2", t):
                    continue
                x, y = recette.lieu
                self.retours[signature] += 1
                self.pilote.prendre(Ordre26(mouvement=("goto", (x, y)), texte=f"GOTO {x} {y}"), t)
                self._ouvrir(f"GOTO {x} {y}", t, "verbe")
                self._compter("options_retour")
                return True
            xy = self._marque(lieu)
            if xy is None or not self._prendre("P2", t):
                continue
            ops = [Op21("viser", xy=xy, ms=0), Op21("appui", touches=touches)] if touches else [
                Op21("clic", xy=xy, boutons=("left",))]
            if self.pilote.actif:
                self.pilote.finir("transaction")
            self.file.clear()
            self.reseau = (ops, None)
            self._compter("transactions_rejouees")
            return True
        return self._fermer_modale(t)

    def _fermer_modale(self, t):
        """A window opened by a purchase, with nothing left worth buying: close it, once, and check it did."""
        if self.modale is None:
            return False
        avant, quand = self.modale
        if self._signature() == avant or t-quand > 30.:
            self.modale = None
            return False
        if t-quand < 3. or self.echap_inutile or any(self.economie.pret(s) for s in self.economie.recettes):
            return False
        if not self._prendre("P2", t):
            return False
        croix = next((self.vision.mapper.natif_vers_grille((boite[0]+boite[2])/2, (boite[1]+boite[3])/2)
                      for boite, texte in self.hud.textes if texte.strip().lower() in FERMER26B), None)
        self.reseau = ([Op21("clic", xy=croix, boutons=("left",))] if croix else [Op21("appui", touches=("Escape",))],
                       None)
        self.echap_inutile = True                            # tried once per episode: a key that pauses is not
        self._compter("modales_fermees")                     # pressed again
        return True

    # ---- P3: the tile world ----
    def _grille_possible(self, t):
        if self.etat != "playing" or self._temps_reel(t) or self.grille_refusee:
            return False
        # once key presses were seen to jump the player tile by tile, this is a tile world whatever else is
        # measured; before that, a player already found gliding under held keys is not worth the probes
        return self.monde.look_joueur is not None or self.causal.jugement is None

    def _regarder26b(self, t):
        """Read the still frame into the tile world, once per frame."""
        if self.lu_t == self.vision.t:
            return self.monde.lecture is not None
        self.lu_t = self.vision.t
        if self.monde.trame is None and self.monde.compte["fft_essais"] >= 6 and not self.vision.scene.rupture \
                and self.monde.foulee.maille() is None:
            return False
        libre = (self.attente_pas is None and not self.marche and not self.tenues and not self.reste
                 and t-self.t_envoi >= .6)
        lu = self.monde.regarder(self.vision.rgb, self.vision.gris, self.vision.mapper.roi_analyse(), t, libre=libre)
        if self.monde.hors_trame >= 3 and not self.grille_refusee:
            self.grille_refusee = True                       # things slide across the tiles: not a tile world
            self._compter("grille_refusee")
        if lu and self.monde.salle() != self.salle_vue:
            self.salle_vue, self.evenement_t = self.monde.salle(), t
        return lu

    def _pas_route(self, obs, t):
        if self.monde.lecture is not None:
            self.monde.attendre(self.file[0])
        self.gris_avant = self.vision.gris
        self.plateau_avant = None if self.monde.lecture is None else self.monde.lecture.types.copy()
        return super()._pas_route(obs, t)

    def _saut(self):
        """What the last key press did to the picture: "saut" when something jumped by more than its size
        (its stride feeds the lattice), "glisse" when something small slid, None otherwise."""
        if self.gris_avant is None or self.gris_avant.shape != self.vision.gris.shape:
            return None
        saut = deplacement26b(self.gris_avant, self.vision.gris, self.vision.mapper.roi_analyse())
        if saut is not None:
            self.sauts += 1
            dx, dy, x, y = saut
            self.monde.foulee.noter(dx, dy, x[0] if isinstance(x, list) else x, y[0] if isinstance(y, list) else y)
            return "saut"
        change = float((np.abs(self.vision.gris.astype(np.int16)-self.gris_avant) >= 18).mean())
        return "glisse" if .0005 < change < .02 else None

    def _verifier_pas(self, t):
        """A step was played: the tile world judges it when there is one, Phase 26A's test otherwise."""
        if self.pas_grille:
            return False                                     # the step was planned this decision: not sent yet
        if self.attente_pas is None or not self._grille_possible(t):
            return super()._verifier_pas(t)
        if self.monde.trame is None:
            if self.vision.calme >= 2 and t-self.attente_pas[3] >= .38:
                self._saut()                                 # no lattice in the picture: the strides may give one
            return super()._verifier_pas(t)
        touche, _, _, quand = self.attente_pas
        if self.vision.calme < 2 and self.vif_t != t:
            return False
        if not self._regarder26b(t):
            if t-quand < 1.6:                                # a room is settling
                return False
            self.attente_pas = None
            self.file.clear()
            self.marche.clear()
            return True
        self.attente_pas = None
        connu = self.monde.joueur is not None
        resultat = self.monde.pas(touche, t)
        self._compter("grille_"+resultat.genre)
        self.rapides = self.rapides+1 if resultat.genre in ("avance", "pousse") and t-quand <= .42 else 0
        if self.monde.hors_trame >= 3 and not self.grille_refusee:
            self.grille_refusee = True                       # things slide across the tiles: not a tile world
            self._compter("grille_refusee")
        if not connu and resultat.genre == "inconnu":
            if self.monde.sondes <= SONDES_GRILLE26B and self._saut() == "glisse" and not self.monde._mouvements(
                    self.monde._avant or self.monde.lecture, self.monde.lecture)[0]:
                self.glisses += 1                            # the key slid something: no tile jumped
                if self.glisses >= GLISSES26B:
                    self.grille_refusee = True
                    self._compter("grille_refusee")
            self._noter_plateau(touche, t)
        if resultat.genre not in ("avance", "pousse"):
            self.file.clear()
            self.marche.clear()
            if resultat.genre == "bloque":
                self._compter("routes_murs")
                self._clore(t, f"{touche} is blocked here")
        self.sondes.effet(0 if resultat.genre == "bloque" else 1)
        return True

    def _recevoir(self, t, ttc, calme):
        ordre = super()._recevoir(t, ttc, calme)
        if self._palier_transaction(t):
            return None                                      # P2 before the model's reply
        if not self._grille_possible(t):
            self.plan_grille = False
            self.marche.clear()
            return self._palier_modele(t, self._palier_outils(t, calme, ordre))
        if self._marcher(t):
            return None                                      # P3 before P5: the model's reply waits its turn
        return self._palier_modele(t, self._palier_outils(t, calme, ordre))

    def _marcher(self, t):
        """P3, one verified step per decision when the game answers at once.

        A step is judged as soon as the picture changed and stood still for two frames; one that changed
        nothing is judged only after the time a slow game may take to answer. The next step leaves in the
        same decision. True while the tile world holds the hand."""
        if self.attente_pas is not None and self.plan_grille:
            quand = self.attente_pas[3]
            bouge = self.vision.change_t > quand+.01
            if not ((bouge and self.vision.calme >= 2) or (t-quand >= .38 and self.vision.calme >= 3)):
                # an action starts one decision after it was sent, and what it did often shows in the last
                # frame of that decision: in a game seen to answer every step at once, a frame that reads
                # as the step done is judged now, and the next step leaves a decision earlier
                if not (self.rapides >= RAPIDES26B and bouge and self.vision.calme == 0 and t-quand <= .25
                        and self.monde.joueur is not None and self._regarder26b(t)
                        and self.monde.vu_avancer(self.attente_pas[0])):
                    return True
                self.vif_t = t
                self._compter("grille_vifs")
            self._verifier_pas(t)
            if self.attente_pas is not None:
                return True                                  # a room is settling
        if self.attente_pas is not None or self.file or self.pilote.actif or self.reseau:
            return False                                     # a route of the model is being played
        if self.reste > .2:
            return bool(self.marche)                         # the program before it is still running
        if not self.marche:
            self.plan_grille = False
            if (self.vision.calme < 2 and self.vif_t != t) or not self._regarder26b(t) or not (
                    self.monde.joueur is not None or self.monde.sondes < SONDES_GRILLE26B):
                return False
            self.monde.prudent = self.horizon.prudence(t) > .6
            self.monde.reserve = self._reserve_vies()
            plan = self.monde.proposer(self.directions)
            if not plan or not self._prendre("P3", t):
                return False
            self.marche.extend(plan)
            self._compter("grille_troncons")
            self._compter("grille_pas", len(plan))
        touche = self.marche.popleft()
        self.monde.attendre(touche)
        self.gris_avant = self.vision.gris
        self.plateau_avant = None if self.monde.lecture is None else self.monde.lecture.types.copy()
        self.reseau = ([Op21("appui", touches=(touche,))], None)
        self.attente_pas = (touche, None, None, t)
        self.plan_grille = self.pas_grille = True
        self.palier_t = t
        return True

    def _reserve_vies(self):
        """Lives left beyond the last one, read off the HUD; None when no life counter is read."""
        vies = [c.valeur for cle, c in self.hud.compteurs.items() if c.valeur is not None and not c.horloge
                and set(cle.split()) & MOTS_VIE26]
        return max(0, int(min(vies))-1) if vies else None

    def _palier_modele(self, t, ordre):
        """P5: the model's reply plays unless a higher tier played within the last second, or unless it is
        the command already sent again and again for nothing."""
        if ordre is None or self.etat != "playing":
            return ordre
        if not self._prendre("P5", t):
            return None
        return self._relancer(t, ordre)

    def _relancer(self, t, ordre):
        """Repeat breaker. The same command four times with the same result while nothing new was seen for
        twelve seconds: the next identical reply is not played, code explores in its place. The command gets
        one new try every six seconds, and all of them when the score, the room or what is carried changes."""
        commande = (ecrire21(ordre.brut) if ordre.brut else ordre.texte)[:70]     # as the log names it
        if self.bannies and max(self.gain_t, self.evenement_t) > self.ban_t:
            self.bannies.clear()
            self.steriles.clear()
        ligne = self.derniere_ligne or ""
        quand = self.bannies.get(commande)
        if quand is None or t-quand >= BAN26B:
            if not ligne.startswith(commande+" -> ") or not (ligne in self.steriles or (
                    self.repete >= REPETE26B and self.chien.niveau(t) >= 1)):
                self.bannies.pop(commande, None)
                return ordre
            self.bannies[commande] = self.ban_t = t
            self.steriles.add(ligne)
        self._compter("repetitions_refusees")
        return self._explorer(t)

    def _explorer(self, t):
        """What code plays in place of a refused repeat: on a tile world a walk to what was least seen; with
        a player that walks freely, the nearest still thing not tried yet; with the mouse alone, the next
        mark that is not dead; else the next direction key."""
        if self._grille_possible(t) and self.monde.joueur is not None:
            if not self.marche and self.vision.calme >= 2 and self._regarder26b(t):
                self.marche.extend(self.monde.errer(self.directions))
                self._compter("explorations_grille", int(bool(self.marche)))
            return None                                      # P3 plays it at the next decision
        if self.pilote.actif and self.pilote.ordre.mouvement == ("to", self.explores[-1] if self.explores else None):
            return None                                      # the walk to the last thing chosen is still flying
        self.explorations += 1
        avatar = self.vision.piste(self.causal.avatar) if self.causal.avatar is not None else None
        if avatar is not None and self.macros26:
            calmes = [p for p in self.vision.entites() if p.id != avatar.id and p.vitesse < 4.
                      and not self.vision.especes.danger(p.espece)]
            if calmes and all(p.id in self.explores for p in calmes):
                self.explores.clear()
            neuves = [p for p in calmes if p.id not in self.explores]
            if neuves:
                p = min(neuves, key=lambda p: abs(p.x-avatar.x)+abs(p.y-avatar.y))
                self.explores.append(p.id)
                self._compter("explorations_entite")
                return Ordre26(mouvement=("to", p.id), texte=f"TO E{p.id}")
        vivantes = [(k, m) for k, m in sorted(self.marques.items())
                    if m[1] not in self.mortes and tuple(m[0]) not in self.clics_morts]
        if self.avec_souris and vivantes and avatar is None:
            k, (xy, signature) = vivantes[self.explorations % len(vivantes)]
            self._compter("explorations_marque")
            return Ordre26(brut=(Op21("clic", tuple(xy), boutons=("left",)),), texte=f"CLICK #{k}",
                           pointeur=("mark", signature))
        if self.directions:
            touche = self.directions[self.explorations % len(self.directions)]
            self._compter("explorations_touche")
            if self._temps_reel(t):
                return Ordre26(brut=(Op21("tenir", touches=(touche,), ms=400),), texte=f"hold {touche} 400")
            return Ordre26(brut=(Op21("appui", touches=(touche,)),), texte=f"tap {touche}")
        return None

    # ---- P4: tools the session validated ----
    def _plateau(self):
        """A board with no player: a lattice, key presses that change tiles, nobody that the keys ever moved
        (a player found once and lost from sight for a while is still a player)."""
        return (self.outils26b and self.monde.trame is not None and self.monde.joueur is None
                and self.monde.look_joueur is None and self.monde.sondes >= SONDES_GRILLE26B
                and not self.grille_refusee)

    def _noter_plateau(self, touche, t):
        if not self.outils26b or self.plateau_avant is None or self.monde.lecture is None:
            return
        apres = self.monde.lecture.types
        if apres.shape != self.plateau_avant.shape:
            return
        gain = 1. if t-self.gain_t <= .6 else 0.
        self.cwm.noter(self.plateau_avant, touche, apres, gain)
        self.uncoup.noter(touche, gain, (apres != self.plateau_avant).any())

    def _proposer_sim(self, code):
        """A simulator the strategist wrote: run on the transitions seen, kept only on its delta-F1."""
        if len(self.cwm.transitions) < 4 or self.bac is None:
            return
        arguments = [[a.tolist(), k] for a, k, _ in self.cwm.transitions]
        ok, predits = self.bac.executer(code, appel="simulate", arguments=arguments)
        if not ok or not isinstance(predits, list) or len(predits) != len(arguments):
            self._compter("sim_rejetes")
            return
        table = {(np.asarray(a).tobytes(), k): p for (a, k, _), p in zip(self.cwm.transitions, predits)}
        adopte = self.cwm.proposer(lambda e, k: table.get((np.asarray(e).tobytes(), k), e), rustine=self.sim_rustine)
        self.sim_rustine = True
        self.sim_code = code if adopte else None
        if adopte:                                           # from now on the sandbox answers for any board
            self.cwm.simuler = self._simuler
        self._compter("sim_adoptes" if adopte else "sim_rejetes")

    def _simuler(self, etat, action):
        ok, suite = self.bac.executer(self.sim_code, appel="simulate", arguments=[[np.asarray(etat).tolist(), action]])
        return suite[0] if ok and suite else etat

    def _cle_outil(self):
        mode = "menu" if self.etat != "playing" else "discret"
        phase = (self.memoire.playbook().splitlines() or [""])[0][:24]
        return mode, self.monde.salle(), phase

    def _etat_outils(self, t):
        """What a script may read: plain lists, nothing of the agent."""
        monde, grille = self.monde, self.vision.mapper.analyse_vers_grille
        entites = [{"id": p.id, "kind": "you" if p.id == self.causal.avatar else "thing", "color": None,
                    "xy": list(grille(p.x, p.y)), "moving": p.vitesse >= 8.}
                   for p in self.vision.entites() if not p.texte]
        libres = []
        if monde.lecture is not None and monde.trame is not None:
            libres = [[r, c] for r in range(monde.trame.lignes) for c in range(monde.trame.colonnes)
                      if monde.passable((r, c))]
        offres = [{"id": str(s), "cost": sum(r.cout.values()), "rate_gain": (r.taux_apres or 0.)-r.taux_avant}
                  for s, r in self.economie.recettes.items()]
        return {"entities": entites, "free": libres, "player": list(monde.joueur) if monde.joueur else None,
                "boxes": sorted(list(c) for c in monde.caisses()) if monde.lecture is not None else [],
                "upgrades": offres, "contacts": [[float(x) if isinstance(x, (int, float)) else str(x) for x in c[:3]]
                                                 for c in list(self.vision.contacts)[-20:]],
                "rooms": {f"{k[0]}:{k[1]}": list(v) for k, v in monde.salles.graphe().items()},
                "time_left": self.horizon.duree-t}

    def _palier_outils(self, t, calme, ordre):
        """P4: a validated simulator or a cached script plays instead of a request, when the game waits."""
        if not self.outils26b or self.etat != "playing" or self._temps_reel(t) or ordre is not None:
            return ordre
        if not calme or self.file or self.attente_pas is not None or self.pilote.actif or self.reseau:
            return ordre
        if self._plateau() and self._regarder26b(t):
            touches = [k for k in self.directions if k.startswith("Arrow")] or list(self.directions)
            choix = None
            if self.cwm.simuler is not None and self.sim_code is not None:
                choix = self.cwm.planifier(self.monde.lecture.types, touches)
            choix = choix or self.uncoup.choisir(touches)
            if choix is not None and self._prendre("P4", t):
                self.plateau_avant = self.monde.lecture.types.copy()
                self.file.append(choix)
                self._compter("plateau_coups")
                self._compter("plateau_cwm", int(self.cwm.simuler is not None))
                return None
        if self.outils.scripts and self.job.future is None:
            texte = self.outils.rejouer(self._cle_outil(), self._etat_outils(t))
            if isinstance(texte, str):
                rejoue = lire26(texte, macros=self.macros26, souris=self.avec_souris)
                if rejoue is not None and self._prendre("P4", t):
                    self._compter("outils_rejoues")
                    return rejoue
        return ordre

    # ---- what the model is told ----
    def _faits(self, t, marques):
        lignes = super()._faits(t, marques)
        ajouts = []
        if self.etat == "playing" and self._grille_possible(t) and self.monde.lecture is not None:
            if self.monde.joueur is not None:
                lignes = [l for l in lignes if not l.startswith("YOU: unknown")]
            ajouts += self.monde.faits()
        if self.etat == "playing" and self.carte.transitions and self.salle_libre is not None \
                and self.monde.look_joueur is None:
            ajouts.append(self._carte_texte())
        if self.bannies and self.etat == "playing":
            lignes = [l for l in lignes if not l.startswith("The last command was repeated")]
            ajouts.append("REFUSED, it did nothing: "+list(self.bannies)[-1][:40]+" (send another command)")
        pleins = self.economie.pleins()
        if pleins:
            ajouts.append("FULL: "+", ".join(pleins[:4])+" (taking more of it does nothing: use it)")
        for signature, r in list(self.economie.recettes.items())[:3]:
            cout = ", ".join(f"{k} {v:g}" for k, v in r.cout.items()) or "nothing read"
            gain = ", ".join(f"{k} +{v:g}" for k, v in r.gain.items()) or "nothing read"
            pret = " READY" if self.economie.pret(signature) else ""
            ajouts.append(f"WORKED {r.n}x: costs {cout} -> gives {gain}{pret}")
        niveau = self.chien.niveau(t) if self.etat == "playing" else 0
        if niveau >= 3:
            ajouts.append("STUCK for a minute: leave this place, or use a restart key if the controls name one")
        elif niveau >= 1:
            ajouts.append("NO PROGRESS for "+("30" if niveau == 2 else "12")+" s: do something else")
        lignes[1:1] = [l for l in ajouts if l not in lignes]
        return lignes

    def _carte_texte(self):
        """One line for the model: where this room is on the map, which sides were taken, which never."""
        carte, salle = self.carte, self.salle_libre
        x, y, _ = carte.coords[salle]
        prises, fermees, neuves = [], [], []
        for sens, nom in COTES26B.items():
            arete = carte.aretes.get((salle, ("side", *sens)))
            if arete is None:
                neuves.append(nom)
            elif arete[0] is not None:
                xa, ya, _ = carte.coords[arete[0]]
                prises.append(f"{nom}->{xa},{ya}")
            elif arete[1] == VERROU26B:
                fermees.append(nom)
            else:
                neuves.append(nom)
        texte = f"ROOM {x},{y} on the map (visit {carte.visites[salle]}, {len(carte.signatures)} rooms seen)"
        if prises:
            texte += "; sides taken: "+", ".join(prises)
        if fermees:
            texte += "; no way out: "+", ".join(fermees)
        return texte+"; sides never taken: "+(", ".join(neuves) or "none")

    # ---- the archive, the watchdog, the telemetry ----
    def _telemetrer(self, t, action):
        if self.etat != "playing" or self.vision.gris is None:
            return
        score = self.hud.score()
        boite = self.vision.mapper.roi_analyse()
        if t-self.archive_t >= 1. and self.vision.calme >= 1:
            self.archive_t = t
            nouveau = self.archive.voir(phash26(self.vision.gris, boite), score, t)
            progres = nouveau or (score is not None and self.score_vu is not None and score > self.score_vu)
            self.chien.battre(t, progres)
            self._compter("etats_nouveaux", int(nouveau))
            alerte = self.chien.alerte(t)
            if alerte:
                self._compter(f"chien_{alerte}")
                if alerte >= 2:
                    self.prochain_blocage = min(self.prochain_blocage, t)    # another plan is asked for
            if score is not None:
                if self.score_vu is not None and score > self.score_vu:
                    self.normaliseur.normer(score-self.score_vu)
                self.score_vu = score
        traits = Telemetrie26b.traits(self.vision.suivi.pistes, self.causal.avatar,
                                      max(1, boite[2]-boite[0]), max(1, boite[3]-boite[1]))
        self.telemetrie.noter(t, traits, action.meta.get("commande26") or action.tool, score)
        mobiles = sum(1 for p in self.vision.suivi.pistes if p.vitesse >= 8. and not p.texte)
        self.telemetrie.empreinte(t, (float(self._temps_reel(t)), float(self.avec_souris),
                                      float(self.monde.trame is not None), float(bool(self.vision.gravite.g)),
                                      min(1., mobiles/8.)))

    def _changer(self, etat, t):
        avant = self.etat
        change = super()._changer(etat, t)
        if change:
            self.marche.clear()
            self.plan_grille = self.pas_grille = False
            self.rapides = 0
        if change and etat == "over" and avant == "playing":
            self.telemetrie.mort(t)
            self.horizon.mort(t, self.score_vu)
        elif change and etat == "playing":
            self.horizon.naissance(t, self.score_vu)
            self.chien.battre(t, True)
        return change

    def contrats(self, t):
        """Views for the phases to come: the agent's own objects, never copies."""
        return {"episode": EpisodeState(self.episode_uid, t, self.etat, self._temps_reel(t), self.score_vu),
                "pistes": MotTrackBuffer(self.vision.suivi.pistes, t),
                "regles": CausalRuleTable(self.monde.croyance.comptes),
                "grille": GridWorldState(None if self.monde.lecture is None else self.monde.lecture.types,
                                         self.monde.joueur, self.monde.salle()),
                "archive": GoExploreArchive(self.archive.cellules),
                "economie": EconomicGraph(self.economie.recettes, self.economie.series),
                "recompense": self.normaliseur}

    # ---- reports ----
    def bilan26(self):
        bilan = super().bilan26()
        monde = self.monde
        bilan["grille26b"] = {"trame": None if monde.trame is None else {
            "source": monde.trame.source, "pas": [round(float(monde.trame.tw), 2), round(float(monde.trame.th), 2)],
            "taille": [monde.trame.colonnes, monde.trame.lignes]},
            "joueur": monde.joueur is not None, "refusee": self.grille_refusee,
            "salles": len(monde.salles.signatures), "transitions": monde.salles.transitions,
            "aretes": {f"{k[0]}:{k[1]}": list(v) for k, v in list(monde.salles.graphe().items())[:40]},
            "compte": {k: (float(v) if isinstance(v, float) else int(v)) for k, v in monde.compte.items()},
            "sens": {k: list(v.most_common(1)[0][0]) for k, v in monde.sens.items()}}
        bilan["paliers26b"] = dict(self.paliers)
        bilan["carte26b"] = {"salles": len(self.carte.signatures), "transitions": self.carte.transitions,
                             "aretes": {f"{k[0]}:{COTES26B.get(tuple(k[1][1:]), k[1])}": list(v)
                                        for k, v in list(self.carte.graphe().items())[:40]}}
        bilan["transactions26b"] = {"garde": dict(self.garde.compte), "recettes": len(self.economie.recettes),
                                    "pleins": self.economie.pleins(), "mortes": len(self.garde.mortes)}
        bilan["outils26b"] = None if not self.outils26b else {
            "bac": dict(self.bac.compte), "rlimit": self.bac.rlimit, "scripts": len(self.outils.scripts),
            "session": dict(self.outils.compte), "cwm": dict(self.cwm.compte), "f1": round(self.cwm.f1, 3)}
        bilan["mandataire26b"] = dict(self.client.compte)
        bilan["telemetrie26b"] = {**self.telemetrie.bilan(), "etats_archive": len(self.archive.cellules),
                                  "chien": self.chien.niveau_vu, "vies": len(self.horizon.vies)}
        return bilan

    def fermer(self, delai=17.):
        super().fermer(delai)
        if self.bac is not None:
            self.bac.fermer()
        if self.tampon is not None:
            self.tampon.fermer()
            self.tampon = None
