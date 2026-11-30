// Hidden controls: the arrow keys steer the orb through a mapping drawn from the seed; X dashes.
(function (G) {
  const N = G.Noyau20;
  const FLECHES = ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'];
  const VECTEURS = [[-1, 0], [1, 0], [0, -1], [0, 1]];

  function correspondance() {
    for (;;) {
      const p = N.melanger([0, 1, 2, 3]);
      if (p.some((v, i) => v !== i)) return p;
    }
  }

  function plot(s) {
    for (;;) {
      const p = { x: N.rand(40, 760), y: N.rand(70, 470) };
      if (N.dist(p, s) > 220) return p;
    }
  }

  function piques(s) {
    const n = 3 + Math.floor(s.pads / 4);
    while (s.piques.length < n) {
      const horizontal = Math.random() < 0.5;
      s.piques.push({ x: N.rand(60, 740), y: N.rand(80, 460), v: N.rand(60, 110) * (Math.random() < 0.5 ? -1 : 1),
        horizontal });
    }
  }

  N.definir('inverse20', {
    init() { return { ecran: 'titre', score: 0, morts: 0, runs: [], vies: 0, carte: correspondance(), pads: 0 }; },
    nouvelle(s) {
      Object.assign(s, { ecran: 'jeu', score: 0, vies: 3, invul: 0, x: 400, y: 260, dash: 0, recharge: 0,
        dir: [1, 0], piques: [], pads: 0, t: 0 });
      s.cible = plot(s);
      piques(s);
    },
    step(s, inp, dt) {
      if (s.ecran !== 'jeu') {
        if (N.appuye(inp, 'x')) this.nouvelle(s);
        return;
      }
      s.t += dt;
      let dx = 0, dy = 0;
      FLECHES.forEach((k, i) => {
        if (inp.held.has(k)) { dx += VECTEURS[s.carte[i]][0]; dy += VECTEURS[s.carte[i]][1]; }
      });
      if (dx || dy) s.dir = [Math.sign(dx), Math.sign(dy)];
      s.recharge -= dt;
      if (N.appuye(inp, 'x') && s.recharge <= 0) { s.dash = 0.25; s.recharge = 1; }
      s.dash -= dt;
      const v = s.dash > 0 ? 520 : 180;
      const [mx, my] = s.dash > 0 && !dx && !dy ? s.dir : [dx, dy];
      const n = Math.hypot(mx, my) || 1;
      s.x = N.clamp(s.x + mx / n * v * dt, 14, 786);
      s.y = N.clamp(s.y + my / n * v * dt, 50, 486);
      for (const p of s.piques) {
        if (p.horizontal) p.x += p.v * dt; else p.y += p.v * dt;
        if (p.x < 30 || p.x > 770) p.v *= -1;
        if (p.y < 70 || p.y > 470) p.v *= -1;
        p.x = N.clamp(p.x, 30, 770);
        p.y = N.clamp(p.y, 70, 470);
      }
      if (N.dist(s, s.cible) < 30) {
        s.score += 10;
        s.pads += 1;
        s.cible = plot(s);
        piques(s);
      }
      s.invul -= dt;
      if (s.invul <= 0 && s.piques.some(p => N.dist(p, s) < 26)) { s.vies -= 1; s.invul = 1.5; }
      if (s.vies <= 0) {
        s.ecran = 'fin';
        s.morts += 1;
        s.runs.push(s.score);
      }
    },
    lire(s) {
      return N.lecture(s.ecran, s.score, { deaths: s.morts, runs: s.runs.slice(-30), lives: s.vies, pads: s.pads });
    },
    draw(ctx, s) {
      N.fond(ctx, '#0e1f1f');
      if (s.ecran === 'titre') {
        N.texte(ctx, 'ODD COMPASS', 400, 200, 48, '#8ff0c8');
        N.texte(ctx, 'Press X to start', 400, 290, 24);
        return;
      }
      N.disque(ctx, s.cible.x, s.cible.y, 24, '#2be38a');
      N.disque(ctx, s.cible.x, s.cible.y, 14, '#c6ffe0');
      for (const p of s.piques) {
        ctx.fillStyle = '#ff3d3d';
        ctx.beginPath();
        ctx.moveTo(p.x, p.y - 16);
        ctx.lineTo(p.x - 14, p.y + 12);
        ctx.lineTo(p.x + 14, p.y + 12);
        ctx.fill();
      }
      if (s.invul <= 0 || Math.floor(s.t * 10) % 2) N.disque(ctx, s.x, s.y, 12, s.dash > 0 ? '#fff' : '#ffd84a');
      N.texte(ctx, `Score ${s.score}`, 12, 20, 20, '#fff', 'left');
      N.texte(ctx, `Lives ${Math.max(0, s.vies)}`, 788, 20, 20, '#fff', 'right');
      if (s.ecran === 'fin') {
        N.texte(ctx, 'ORB SHATTERED', 400, 220, 44, '#ff5d5d');
        N.texte(ctx, 'Press X to try again', 400, 290, 24);
      }
    },
  });
})(globalThis);
