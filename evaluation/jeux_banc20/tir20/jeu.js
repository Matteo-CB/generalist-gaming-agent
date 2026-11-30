// Top-down shooter: move, aim with the mouse, fire at moving drones; crates block shots.
(function (G) {
  const N = G.Noyau20;
  const HAUT = 36;

  function boite(s, p, r = 0) {
    return s.caisses.some(c => p.x > c.x - r && p.x < c.x + c.w + r && p.y > c.y - r && p.y < c.y + c.h + r);
  }

  function drone(s) {
    const bord = N.randint(0, 3);
    const x = bord === 0 ? 20 : bord === 1 ? 780 : N.rand(40, 760);
    const y = bord === 2 ? HAUT + 20 : bord === 3 ? 480 : N.rand(HAUT + 40, 460);
    const a = N.rand(0, 2 * Math.PI), v = N.rand(70, 120) + s.t * 0.3;
    s.drones.push({ x, y, vx: Math.cos(a) * v, vy: Math.sin(a) * v, tir: N.rand(2, 4), phase: N.rand(0, 6) });
  }

  N.definir('tir20', {
    init() { return { ecran: 'titre', score: 0, morts: 0, runs: [], vies: 0, tirs: 0 }; },
    nouvelle(s) {
      const caisses = [];
      while (caisses.length < 7) {
        const c = { x: N.rand(80, 680), y: N.rand(HAUT + 40, 400), w: N.rand(40, 90), h: N.rand(40, 90) };
        if (Math.abs(c.x + c.w / 2 - 400) > 70 || Math.abs(c.y + c.h / 2 - 260) > 70) caisses.push(c);
      }
      Object.assign(s, { ecran: 'jeu', score: 0, vies: 3, invul: 0, x: 400, y: 260, balles: [], ennemies: [],
        drones: [], caisses, recharge: 0, t: 0 });
    },
    step(s, inp, dt) {
      if (s.ecran !== 'jeu') {
        if (N.appuye(inp, 'Space')) this.nouvelle(s);
        return;
      }
      s.t += dt;
      const [dx, dy] = N.axes(inp);
      const nx = N.clamp(s.x + dx * 200 * dt, 14, 786), ny = N.clamp(s.y + dy * 200 * dt, HAUT + 14, 486);
      if (!boite(s, { x: nx, y: s.y }, 12)) s.x = nx;
      if (!boite(s, { x: s.x, y: ny }, 12)) s.y = ny;
      s.recharge -= dt;
      if ((inp.down || inp.clicks.length) && s.recharge <= 0) {
        const a = Math.atan2(inp.mouse.y - s.y, inp.mouse.x - s.x);
        s.balles.push({ x: s.x, y: s.y, vx: Math.cos(a) * 520, vy: Math.sin(a) * 520 });
        s.recharge = 0.25;
        s.tirs += 1;
      }
      while (s.drones.length < Math.min(6, 3 + Math.floor(s.t / 60))) drone(s);
      for (const d of s.drones) {
        d.phase += dt;
        d.x += (d.vx + Math.sin(d.phase * 2) * 40) * dt;
        d.y += d.vy * dt;
        if (d.x < 15 || d.x > 785) d.vx *= -1;
        if (d.y < HAUT + 15 || d.y > 485) d.vy *= -1;
        if (boite(s, d, 10)) { d.vx *= -1; d.vy *= -1; d.x += d.vx * dt * 2; d.y += d.vy * dt * 2; }
        d.x = N.clamp(d.x, 15, 785);
        d.y = N.clamp(d.y, HAUT + 15, 485);
        d.tir -= dt;
        if (d.tir <= 0) {
          d.tir = N.rand(2.5, 4);
          const a = Math.atan2(s.y - d.y, s.x - d.x);
          s.ennemies.push({ x: d.x, y: d.y, vx: Math.cos(a) * 160, vy: Math.sin(a) * 160 });
        }
      }
      for (const b of [...s.balles, ...s.ennemies]) { b.x += b.vx * dt; b.y += b.vy * dt; }
      const dehors = b => b.x < 0 || b.x > 800 || b.y < HAUT || b.y > 500 || boite(s, b);
      s.balles = s.balles.filter(b => {
        if (dehors(b)) return false;
        const d = s.drones.find(e => N.dist(e, b) < 17);
        if (!d) return true;
        d.mort = true;
        s.score += 10;
        return false;
      });
      s.drones = s.drones.filter(d => !d.mort);
      s.ennemies = s.ennemies.filter(b => !dehors(b));
      s.invul -= dt;
      if (s.invul <= 0 && (s.ennemies.some(b => N.dist(b, s) < 15) || s.drones.some(d => N.dist(d, s) < 26))) {
        s.vies -= 1;
        s.invul = 1.5;
        s.ennemies = s.ennemies.filter(b => N.dist(b, s) >= 15);
      }
      if (s.vies <= 0) {
        s.ecran = 'fin';
        s.morts += 1;
        s.runs.push(s.score);
      }
    },
    lire(s) {
      return N.lecture(s.ecran, s.score, { deaths: s.morts, runs: s.runs.slice(-30), lives: s.vies, shots: s.tirs });
    },
    draw(ctx, s, inp) {
      N.fond(ctx, '#2a2f26');
      if (s.ecran === 'titre') {
        N.texte(ctx, 'RANGE RUNNER', 400, 200, 48, '#cde86f');
        N.texte(ctx, 'Press Space to start', 400, 290, 24);
        return;
      }
      ctx.fillStyle = '#111';
      ctx.fillRect(0, 0, 800, HAUT);
      for (const c of s.caisses) { ctx.fillStyle = '#8a6a3c'; ctx.fillRect(c.x, c.y, c.w, c.h); }
      for (const d of s.drones) N.disque(ctx, d.x, d.y, 14, '#ff8c2e');
      for (const b of s.balles) N.disque(ctx, b.x, b.y, 4, '#fff8a0');
      for (const b of s.ennemies) N.disque(ctx, b.x, b.y, 5, '#ff3b3b');
      if (s.invul <= 0 || Math.floor(s.t * 10) % 2) N.disque(ctx, s.x, s.y, 12, '#4fc3ff');
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(inp.mouse.x, inp.mouse.y, 9, 0, 2 * Math.PI);
      ctx.stroke();
      N.texte(ctx, `Score ${s.score}`, 12, 18, 20, '#fff', 'left');
      N.texte(ctx, `Lives ${Math.max(0, s.vies)}`, 788, 18, 20, '#fff', 'right');
      if (s.ecran === 'fin') {
        N.texte(ctx, 'DOWNED', 400, 220, 44, '#ff5d5d');
        N.texte(ctx, 'Press Space to run again', 400, 290, 24);
      }
    },
  });
})(globalThis);
