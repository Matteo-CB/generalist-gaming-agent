// Gathering and crafting: collect resources with the keyboard, craft by pointing at a bench slot and pressing a
// digit; creatures roam the field.
(function (G) {
  const N = G.Noyau20;
  const HAUT = 52, CHAMP = 338, LISIERE = 324, ATELIER = 350, BAS = 408, SAC = 3, VITESSE = 210;
  const CASES = [0, 1, 2, 3].map(i => ({ x: 24 + i * 108, y: 432, w: 96, h: 58 }));
  const BOUTON = { x: 310, y: 300, w: 180, h: 56 };
  const RECETTES = {
    1: { nom: 'Plank', besoin: [2, 0, 0], valeur: 5, duree: 2, couleur: '#c79a55' },
    2: { nom: 'Gear', besoin: [1, 2, 0], valeur: 15, duree: 4, couleur: '#b9c2cc' },
    3: { nom: 'Lens', besoin: [1, 1, 2], valeur: 40, duree: 6, couleur: '#7fe9ff' },
  };
  const NOMS = ['Wood', 'Ore', 'Crystal'], COULEURS = ['#b5803a', '#9aa3ad', '#5fe3ff'];

  // Crystals only grow at the far end of the field; creatures never step onto the workshop floor.
  function noeud(s) {
    const t = Math.random(), type = t < 0.45 ? 0 : t < 0.78 ? 1 : 2;
    for (let k = 0; k < 20; k++) {
      const p = { x: N.rand(30, 770), y: N.rand(HAUT + 12, type === 2 ? 150 : CHAMP - 12), type };
      if (s.noeuds.every(q => N.dist(p, q) > 50)) {
        s.noeuds.push(p);
        return;
      }
    }
  }

  function creature(s) {
    for (let k = 0; k < 20; k++) {
      const e = { x: N.rand(30, 770), y: N.rand(HAUT + 10, 140), cap: N.rand(0, 2 * Math.PI), tCap: N.rand(1, 2.5) };
      if (N.dist(e, s) > 220 || k === 19) {
        s.ennemis.push(e);
        return;
      }
    }
  }

  function dire(s, message) {
    s.message = message;
    s.tMessage = 2.5;
  }

  N.definir('atelier22', {
    init() { return { ecran: 'titre', score: 0, morts: 0, runs: [], vies: 0, fabriques: [0, 0, 0] }; },
    nouvelle(s) {
      Object.assign(s, { ecran: 'jeu', score: 0, vies: 3, invul: 0, x: 400, y: 380, sac: [0, 0, 0], noeuds: [],
        tNoeud: 1.4, ennemis: [], cases: [null, null, null, null], fabriques: [0, 0, 0], t: 0, message: '',
        tMessage: 0 });
      for (let k = 0; k < 5; k++) noeud(s);
      creature(s);
      creature(s);
    },
    cases: CASES,
    recettes: RECETTES,
    bouton: BOUTON,
    step(s, inp, dt) {
      if (s.ecran !== 'jeu') {
        if (N.clic(inp, BOUTON)) this.nouvelle(s);
        return;
      }
      s.t += dt;
      s.tMessage -= dt;
      s.invul -= dt;
      const [dx, dy] = N.axes(inp);
      s.x = N.clamp(s.x + dx * VITESSE * dt, 14, 786);
      s.y = N.clamp(s.y + dy * VITESSE * dt, HAUT, BAS);
      s.tNoeud -= dt;
      if (s.tNoeud <= 0) {
        s.tNoeud = 1.4;
        if (s.noeuds.length < 7) noeud(s);
      }
      // One pocket per resource: a full pocket leaves the node on the ground, the other pockets still fill.
      const i = s.noeuds.findIndex(p => s.sac[p.type] < SAC && N.dist(p, s) < 24);
      if (i >= 0) s.sac[s.noeuds.splice(i, 1)[0].type] += 1;
      for (const k of inp.pressed) {
        const recette = RECETTES[k], c = CASES.findIndex(r => N.dans(inp.mouse, r));
        if (!recette) continue;
        if (c < 0) dire(s, 'Point at a bench slot, then press 1, 2 or 3');
        else if (s.cases[c]) dire(s, 'That bench slot is busy');
        else if (s.y < ATELIER) dire(s, 'Stand on the workshop floor to craft');
        else if (recette.besoin.some((b, r) => s.sac[r] < b)) dire(s, `Not enough resources for a ${recette.nom}`);
        else {
          recette.besoin.forEach((b, r) => { s.sac[r] -= b; });
          s.cases[c] = { objet: Number(k), reste: recette.duree };
        }
      }
      s.cases.forEach((c, i) => {
        if (!c) return;
        c.reste -= dt;
        if (c.reste > 0) return;
        s.score += RECETTES[c.objet].valeur;
        s.fabriques[c.objet - 1] += 1;
        s.cases[i] = null;
      });
      while (s.ennemis.length < Math.min(4, 2 + Math.floor(s.t / 60))) creature(s);
      const dehors = s.y < ATELIER;
      for (const e of s.ennemis) {
        e.tCap -= dt;
        if (e.tCap <= 0) {
          e.tCap = N.rand(1, 2.5);
          e.cap = N.rand(0, 2 * Math.PI);
        }
        const chasse = dehors && N.dist(e, s) < 130;
        const cap = chasse ? Math.atan2(s.y - e.y, s.x - e.x) : e.cap, v = chasse ? 100 : 70;
        e.x += Math.cos(cap) * v * dt;
        e.y += Math.sin(cap) * v * dt;
        if (e.x < 16 || e.x > 784) e.cap = Math.PI - e.cap;
        if (e.y < HAUT + 4 || e.y > LISIERE) e.cap = -e.cap;
        e.x = N.clamp(e.x, 16, 784);
        e.y = N.clamp(e.y, HAUT + 4, LISIERE);
        if (dehors && s.invul <= 0 && N.dist(e, s) < 23) {
          s.vies -= 1;
          s.invul = 1.5;
          s.sac = [0, 0, 0];
          dire(s, 'Ouch! The backpack is lost');
        }
      }
      if (s.vies <= 0) {
        s.ecran = 'fin';
        s.morts += 1;
        s.runs.push(s.score);
      }
    },
    lire(s) {
      return N.lecture(s.ecran, s.score, { deaths: s.morts, runs: s.runs.slice(-30), lives: s.vies,
        planks: s.fabriques[0], gears: s.fabriques[1], lenses: s.fabriques[2] });
    },
    draw(ctx, s, inp) {
      N.fond(ctx, '#18261c');
      if (s.ecran === 'titre') {
        N.texte(ctx, 'TINKER FIELD', 400, 190, 48, '#ffcf70');
        N.bouton(ctx, BOUTON, 'START', '#2a8a4a');
        return;
      }
      ctx.fillStyle = '#7a6a4f';
      ctx.fillRect(0, ATELIER, N.L, N.H - ATELIER);
      N.texte(ctx, 'WORKSHOP FLOOR', 400, 385, 22, 'rgba(255,255,255,.35)');
      ctx.fillStyle = '#2b2620';
      ctx.fillRect(0, 422, N.L, 78);
      for (const p of s.noeuds) {
        if (p.type === 0) {
          ctx.fillStyle = COULEURS[0];
          ctx.fillRect(p.x - 11, p.y - 8, 22, 16);
        } else if (p.type === 1) {
          N.disque(ctx, p.x, p.y, 11, COULEURS[1]);
        } else {
          ctx.fillStyle = COULEURS[2];
          ctx.beginPath();
          ctx.moveTo(p.x, p.y - 14);
          ctx.lineTo(p.x + 10, p.y);
          ctx.lineTo(p.x, p.y + 14);
          ctx.lineTo(p.x - 10, p.y);
          ctx.fill();
        }
      }
      for (const e of s.ennemis) {
        N.disque(ctx, e.x, e.y, 13, '#d94a4a');
        N.disque(ctx, e.x, e.y, 5, '#3a0d0d');
      }
      if (s.ecran === 'fin' || s.invul <= 0 || Math.floor(s.t * 10) % 2) {
        N.disque(ctx, s.x, s.y, 12, '#f2f2f2');
        N.disque(ctx, s.x, s.y, 6, '#2d6cdf');
      }
      CASES.forEach((c, i) => {
        const objet = s.cases[i];
        ctx.fillStyle = objet ? '#3d4a3d' : '#4a4338';
        ctx.fillRect(c.x, c.y, c.w, c.h);
        ctx.strokeStyle = N.dans(inp.mouse, c) ? '#fff' : '#8a7f6c';
        ctx.lineWidth = N.dans(inp.mouse, c) ? 4 : 2;
        ctx.strokeRect(c.x, c.y, c.w, c.h);
        if (!objet) {
          N.texte(ctx, 'free', c.x + c.w / 2, c.y + c.h / 2, 16, '#b8ad98');
          return;
        }
        const r = RECETTES[objet.objet];
        N.texte(ctx, r.nom, c.x + c.w / 2, c.y + 22, 18, r.couleur);
        ctx.fillStyle = r.couleur;
        ctx.fillRect(c.x + 8, c.y + 40, (c.w - 16) * (1 - Math.max(0, objet.reste) / r.duree), 8);
      });
      N.texte(ctx, '1 Plank = 2 wood  (+5)', 470, 440, 15, RECETTES[1].couleur, 'left');
      N.texte(ctx, '2 Gear = 1 wood + 2 ore  (+15)', 470, 461, 15, RECETTES[2].couleur, 'left');
      N.texte(ctx, '3 Lens = 1 wood + 1 ore + 2 crystal  (+40)', 470, 482, 15, RECETTES[3].couleur, 'left');
      ctx.fillStyle = 'rgba(0,0,0,.6)';
      ctx.fillRect(0, 0, N.L, 38);
      N.texte(ctx, `Score ${s.score}`, 12, 19, 20, '#fff', 'left');
      N.texte(ctx, 'Backpack:', 150, 19, 17, '#ddd', 'left');
      NOMS.forEach((nom, r) => N.texte(ctx, `${nom} ${s.sac[r]}/${SAC}`, 245 + r * 115, 19, 17, COULEURS[r], 'left'));
      N.texte(ctx, `Lives ${Math.max(0, s.vies)}`, 788, 19, 20, '#fff', 'right');
      if (s.tMessage > 0) N.texte(ctx, s.message, 400, 60, 17, '#ffe680');
      if (s.ecran === 'fin') {
        ctx.fillStyle = 'rgba(0,0,0,.75)';
        ctx.fillRect(0, 150, 800, 230);
        N.texte(ctx, 'WORKSHOP CLOSED', 400, 215, 44, '#ff5d5d');
        N.bouton(ctx, BOUTON, 'RETRY', '#2a8a4a');
      }
    },
  });
})(globalThis);
