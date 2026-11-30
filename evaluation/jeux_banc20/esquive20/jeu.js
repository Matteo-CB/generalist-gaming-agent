// Reflex arcade: dodge a continuous meteor shower while collecting energy cells.
(function (G) {
  const N = G.Noyau20;
  N.definir('esquive20', {
    init() { return { ecran: 'titre', score: 0, morts: 0, runs: [], bouclier: 0 }; },
    nouvelle(s) {
      Object.assign(s, { ecran: 'jeu', score: 0, bouclier: 3, invul: 0, x: 400, y: 420, meteores: [],
        cellules: [], tMeteore: 0, tCellule: 1, t: 0 });
    },
    step(s, inp, dt) {
      if (s.ecran !== 'jeu') {
        if (N.appuye(inp, 'Enter')) this.nouvelle(s);
        return;
      }
      s.t += dt;
      const [dx, dy] = N.axes(inp);
      s.x = N.clamp(s.x + dx * 240 * dt, 15, 785);
      s.y = N.clamp(s.y + dy * 240 * dt, 45, 485);
      s.tMeteore -= dt;
      if (s.tMeteore <= 0) {
        s.tMeteore = 0.5 * Math.max(0.3, 1 - s.t / 240);
        s.meteores.push({ x: N.rand(0, 800), y: -30, vx: N.rand(-70, 70), vy: N.rand(110, 170) + s.t * 0.6,
          r: N.rand(10, 24) });
      }
      for (const m of s.meteores) { m.x += m.vx * dt; m.y += m.vy * dt; }
      s.meteores = s.meteores.filter(m => m.y < 540 && m.x > -60 && m.x < 860);
      s.tCellule -= dt;
      if (s.tCellule <= 0 && s.cellules.length < 2) {
        s.tCellule = N.rand(2, 4);
        s.cellules.push({ x: N.rand(40, 760), y: N.rand(80, 470), vie: 7 });
      }
      for (const c of s.cellules) {
        c.vie -= dt;
        if (N.dist(c, s) < 26) { c.vie = 0; s.score += 10; }
      }
      s.cellules = s.cellules.filter(c => c.vie > 0);
      s.invul -= dt;
      for (const m of s.meteores) {
        if (s.invul <= 0 && N.dist(m, s) < m.r + 12) {
          m.y = 999;
          s.bouclier -= 1;
          s.invul = 1.5;
        }
      }
      if (s.bouclier <= 0) {
        s.ecran = 'fin';
        s.morts += 1;
        s.runs.push(s.score);
      }
    },
    lire(s) {
      return N.lecture(s.ecran, s.score, { deaths: s.morts, runs: s.runs.slice(-30), lives: s.bouclier });
    },
    draw(ctx, s) {
      N.fond(ctx, '#0b1026');
      if (s.ecran === 'titre') {
        N.texte(ctx, 'METEOR DRIFT', 400, 200, 48, '#ffd34d');
        N.texte(ctx, 'Press Enter to launch', 400, 290, 24);
        return;
      }
      for (const c of s.cellules) N.disque(ctx, c.x, c.y, 10, '#3dfc8a');
      for (const m of s.meteores) N.disque(ctx, m.x, m.y, m.r, '#a0603a');
      if (s.ecran === 'jeu' && (s.invul <= 0 || Math.floor(s.t * 10) % 2)) {
        ctx.fillStyle = '#6cf';
        ctx.beginPath();
        ctx.moveTo(s.x, s.y - 14);
        ctx.lineTo(s.x - 11, s.y + 10);
        ctx.lineTo(s.x + 11, s.y + 10);
        ctx.fill();
      }
      N.texte(ctx, `Points ${s.score}`, 12, 18, 20, '#fff', 'left');
      N.texte(ctx, `Shields ${Math.max(0, s.bouclier)}`, 788, 18, 20, '#fff', 'right');
      if (s.ecran === 'fin') {
        N.texte(ctx, 'CRAFT LOST', 400, 220, 44, '#ff5d5d');
        N.texte(ctx, 'Press Enter to fly again', 400, 290, 24);
      }
    },
  });
})(globalThis);
