// Management and defence with the mouse: drills mine gold, turrets protect the core; hover + key or click to build.
(function (G) {
  const N = G.Noyau20;
  const W = 16, H = 9, T = 50;
  const BOUTONS = [{ x: 200, y: 455, w: 170, h: 40, outil: 1, label: 'DRILL 20' },
    { x: 430, y: 455, w: 170, h: 40, outil: 2, label: 'TURRET 40' }];
  const COUT = { 1: 20, 2: 40 };
  const cle = (x, y) => y * W + x;
  const tuile = p => (p.y < H * T ? [Math.floor(p.x / T), Math.floor(p.y / T)] : null);

  function construire(s, outil, case_) {
    if (!case_) return;
    const [x, y] = case_, k = cle(x, y);
    if (x < 0 || y < 0 || x >= W || y >= H || x === 0 || s.batiments.has(k) || s.or < COUT[outil]) return;
    if (outil === 1 && !s.cristaux.has(k)) return;
    if (outil === 2 && s.cristaux.has(k)) return;
    s.or -= COUT[outil];
    s.batiments.set(k, { type: outil, recharge: 0 });
    s.constructions += 1;
  }

  N.definir('colonie20', {
    init() { return { ecran: 'titre', mine: 0, morts: 0, runs: [], constructions: 0, coeur: 0 }; },
    nouvelle(s) {
      const cristaux = new Set();
      while (cristaux.size < 11) cristaux.add(cle(N.randint(2, 12), N.randint(0, H - 1)));
      Object.assign(s, { ecran: 'jeu', mine: 0, or: 50, coeur: 10, cristaux, batiments: new Map(), ennemis: [],
        vague: 0, tVague: 18, outil: 0, t: 0, constructions: 0 });
    },
    step(s, inp, dt) {
      if (s.ecran !== 'jeu') {
        if (inp.clicks.length) this.nouvelle(s);
        return;
      }
      s.t += dt;
      for (const k of inp.pressed) if (k === '1' || k === '2') construire(s, Number(k), tuile(inp.mouse));
      for (const c of inp.clicks) {
        const b = BOUTONS.find(r => N.dans(c, r));
        if (b) s.outil = b.outil;
        else if (s.outil) construire(s, s.outil, tuile(c));
      }
      for (const [k, b] of s.batiments) {
        if (b.type === 1) { s.or += 3 * dt; s.mine += 3 * dt; continue; }
        b.recharge -= dt;
        const centre = { x: (k % W + 0.5) * T, y: (Math.floor(k / W) + 0.5) * T };
        const cible = s.ennemis.filter(e => N.dist(e, centre) < 2.6 * T).sort((a, b2) => a.x - b2.x)[0];
        if (cible && b.recharge <= 0) { cible.pv -= 1; b.recharge = 0.6; }
      }
      s.tVague -= dt;
      if (s.tVague <= 0) {
        s.vague += 1;
        s.tVague = 24;
        for (let i = 0; i < 2 + s.vague; i++) {
          s.ennemis.push({ x: W * T + 30 + i * 40, y: (N.randint(0, H - 1) + 0.5) * T, pv: 2 + Math.floor(s.vague / 2),
            v: (0.55 + 0.05 * s.vague) * T, mord: 0 });
        }
      }
      for (const e of s.ennemis) {
        const k = cle(Math.floor(e.x / T), Math.floor(e.y / T));
        if (e.x < W * T && s.batiments.has(k)) {
          e.mord += dt;
          if (e.mord > 2) { s.batiments.delete(k); e.mord = 0; }
          continue;
        }
        e.x -= e.v * dt;
        if (e.x < T) { e.pv = 0; s.coeur -= 1; }
      }
      s.ennemis = s.ennemis.filter(e => e.pv > 0);
      if (s.coeur <= 0) {
        s.ecran = 'fin';
        s.morts += 1;
        s.runs.push(Math.floor(s.mine));
      }
    },
    lire(s) {
      return N.lecture(s.ecran, Math.floor(s.mine), { deaths: s.morts, runs: s.runs.slice(-30), lives: s.coeur,
        buildings: s.constructions, wave: s.vague || 0 });
    },
    draw(ctx, s, inp) {
      N.fond(ctx, '#1d1f24');
      if (s.ecran === 'titre') {
        N.texte(ctx, 'HOLLOW OUTPOST', 400, 200, 48, '#9fe0ff');
        N.texte(ctx, 'Click to begin', 400, 290, 24);
        return;
      }
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const k = cle(x, y);
          ctx.fillStyle = x === 0 ? '#2b3b52' : s.cristaux.has(k) ? '#2f6f78' : '#33363d';
          ctx.fillRect(x * T, y * T, T - 1, T - 1);
          if (s.cristaux.has(k)) N.disque(ctx, x * T + 25, y * T + 25, 8, '#7ff7ff');
          const b = s.batiments.get(k);
          if (b) {
            ctx.fillStyle = b.type === 1 ? '#e0a030' : '#9b59d0';
            ctx.fillRect(x * T + 8, y * T + 8, T - 17, T - 17);
          }
        }
      }
      ctx.fillStyle = '#4aa3ff';
      ctx.fillRect(4, H * T / 2 - 40, 40, 80);
      for (const e of s.ennemis) N.disque(ctx, e.x, e.y, 13, '#d94a4a');
      const c = tuile(inp.mouse);
      if (c) { ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.strokeRect(c[0] * T, c[1] * T, T - 1, T - 1); }
      ctx.fillStyle = '#111';
      ctx.fillRect(0, H * T, 800, 50);
      for (const b of BOUTONS) N.bouton(ctx, b, b.label, s.outil === b.outil ? '#c0802a' : '#444a55');
      N.texte(ctx, `Gold ${Math.floor(s.or)}`, 10, 475, 18, '#ffd34d', 'left');
      N.texte(ctx, `Mined ${Math.floor(s.mine)}  Core ${Math.max(0, s.coeur)}`, 790, 475, 18, '#fff', 'right');
      if (s.ecran === 'fin') {
        ctx.fillStyle = 'rgba(0,0,0,.75)';
        ctx.fillRect(0, 160, 800, 150);
        N.texte(ctx, 'OUTPOST LOST', 400, 205, 44, '#ff5d5d');
        N.texte(ctx, 'Click to rebuild', 400, 270, 24);
      }
    },
  });
})(globalThis);
