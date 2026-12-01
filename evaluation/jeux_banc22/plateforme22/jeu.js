// Gravity platformer: precise jumps over pits, patrolling enemies and an exit flag; levels are drawn from the seed.
(function (G) {
  const N = G.Noyau20;
  const T = 40, OY = 20, BASE = 9, VIDE = 99, DEPART = 3;
  const LJ = 24, HJ = 32, LE = 28, HE = 26;
  const VX = 160, VSAUT = 560, GRAVITE = 1500, REBOND = 380, PRIME = 50, SOUS_PAS = 0.0125;

  // Local generator: a level depends only on the seed and its number, so a new run replays the same levels.
  function alea(graine) {
    let e = graine >>> 0;
    return () => {
      e = (e + 0x6D2B79F5) >>> 0;
      let v = Math.imul(e ^ (e >>> 15), e | 1);
      v ^= v + Math.imul(v ^ (v >>> 7), v | 61);
      return ((v ^ (v >>> 14)) >>> 0) / 4294967296;
    };
  }

  // Top of the highest ground under the player's width (a pit is bottomless).
  function plancher(s, x) {
    let y = Infinity;
    for (let c = Math.floor(x / T); c <= Math.floor((x + LJ - 1e-6) / T); c++) y = Math.min(y, OY + s.haut[c] * T);
    return y;
  }

  function placer(s, colonne) {
    s.j = { x: colonne * T + 8, y: OY + s.haut[colonne] * T - HJ, vy: 0, sol: true, coyote: 0 };
  }

  // Column terrain: flats, pits of 2 or 3 tiles, two-tile islands, steps of 1 or 2 tiles, patrolled flats.
  function niveau(s) {
    const r = alea(s.graine + 7919 * s.niveau);
    const ent = (a, b) => a + Math.floor(r() * (b - a + 1));
    const long = Math.min(120, 64 + 8 * s.niveau), fin = DEPART + long, dur = Math.min(1, 0.2 + 0.15 * s.niveau);
    const haut = [], ennemis = [], reperes = [DEPART];
    let h = BASE;
    const plat = (n, repere = true) => {
      if (repere) reperes.push(haut.length);
      for (let i = 0; i < n; i++) haut.push(h);
    };
    const fosse = n => { for (let i = 0; i < n; i++) haut.push(VIDE); };
    plat(DEPART + 5, false);
    while (haut.length < fin - 14) {
      const t = r();
      if (t < 0.3) {
        fosse(r() < 0.7 * dur ? 3 : 2);
        plat(ent(3, 5));
      } else if (t < 0.45) {
        fosse(2);
        plat(2, false);
        fosse(r() < 0.5 * dur ? 3 : 2);
        plat(ent(3, 4));
      } else if (t < 0.7) {
        h = N.clamp(h + [-2, -1, 1, 2][ent(0, 3)], BASE - 3, BASE);
        plat(ent(3, 5));
      } else {
        const x0 = haut.length, n = ent(6, 9);
        plat(n);
        ennemis.push({ x: (x0 + 3) * T, y: OY + h * T - HE, a: (x0 + 2) * T, b: (x0 + n) * T - LE,
          v: (r() < 0.5 ? -1 : 1) * (45 + 40 * dur * r()), vivant: true });
      }
    }
    plat(fin + 6 - haut.length);
    Object.assign(s, { haut, ennemis, reperes, fin, long, loin: 0 });
    placer(s, DEPART);
  }

  function perdre(s) {
    s.vies -= 1;
    if (s.vies <= 0) {
      s.ecran = 'fin';
      s.morts += 1;
      s.runs.push(s.score);
      return;
    }
    let repere = DEPART;
    for (const c of s.reperes) if (c <= s.loin + DEPART) repere = c;
    placer(s, repere);
    s.invul = 1.5;
  }

  N.definir('plateforme22', {
    init() {
      return { ecran: 'titre', score: 0, morts: 0, runs: [], vies: 0, niveau: 0,
        graine: Math.floor(Math.random() * 2147483648) };
    },
    nouvelle(s) {
      Object.assign(s, { ecran: 'jeu', score: 0, acquis: 0, vies: 3, niveau: 1, invul: 0, pause: 0, t: 0 });
      niveau(s);
    },
    // One physics sub-step: horizontal move against the terrain, jump, gravity, landing, enemies, progress.
    avancer(s, h, axe, saut) {
      const j = s.j;
      if (axe) {
        const nx = N.clamp(j.x + axe * VX * h, 0, s.haut.length * T - LJ);
        if (j.y + HJ <= plancher(s, nx) + 0.01) j.x = nx;
        else j.x = axe > 0 ? Math.floor((nx + LJ) / T) * T - LJ : Math.ceil(nx / T) * T;
      }
      j.coyote = j.sol ? 0.08 : j.coyote - h;
      if (saut && j.coyote > 0) { j.vy = -VSAUT; j.sol = false; j.coyote = 0; }
      j.vy += GRAVITE * h;
      const sol = plancher(s, j.x), ny = j.y + j.vy * h;
      if (j.vy >= 0 && j.y + HJ <= sol + 0.01 && ny + HJ >= sol) {
        j.y = sol - HJ;
        j.vy = 0;
        j.sol = true;
      } else {
        j.y = ny;
        j.sol = false;
      }
      s.invul -= h;
      for (const e of s.ennemis) {
        if (!e.vivant) continue;
        e.x += e.v * h;
        if (e.x < e.a) { e.x = e.a; e.v = Math.abs(e.v); } else if (e.x > e.b) { e.x = e.b; e.v = -Math.abs(e.v); }
        if (j.x >= e.x + LE || j.x + LJ <= e.x || j.y >= e.y + HE || j.y + HJ <= e.y) continue;
        if (j.vy > 0 && j.y + HJ - j.vy * h <= e.y + 12) {
          e.vivant = false;
          j.vy = -REBOND;
        } else if (s.invul <= 0) {
          perdre(s);
          return;
        }
      }
      if (j.y > N.H + 40) {
        perdre(s);
        return;
      }
      const colonne = Math.floor((j.x + LJ / 2) / T);
      s.loin = Math.max(s.loin, Math.min(colonne, s.fin) - DEPART);
      s.score = s.acquis + s.loin;
      if (colonne >= s.fin) {
        s.acquis += s.long + PRIME;
        s.score = s.acquis;
        s.niveau += 1;
        s.pause = 1;
        niveau(s);
      }
    },
    step(s, inp, dt) {
      if (s.ecran !== 'jeu') {
        if (N.appuye(inp, 'Enter')) this.nouvelle(s);
        return;
      }
      s.t += dt;
      if (s.pause > 0) {
        s.pause -= dt;
        return;
      }
      const tenu = (...noms) => noms.some(k => inp.held.has(k));
      const axe = (tenu('ArrowRight', 'd') ? 1 : 0) - (tenu('ArrowLeft', 'a') ? 1 : 0);
      const saut = tenu('Space', 'ArrowUp', 'w') || N.appuye(inp, 'Space', 'ArrowUp', 'w');
      const n = Math.max(1, Math.ceil(dt / SOUS_PAS - 1e-9));
      for (let i = 0; i < n && s.ecran === 'jeu' && s.pause <= 0; i++) this.avancer(s, dt / n, axe, saut);
    },
    lire(s) {
      return N.lecture(s.ecran, s.score, { deaths: s.morts, runs: s.runs.slice(-30), lives: s.vies,
        level: s.niveau });
    },
    draw(ctx, s) {
      N.fond(ctx, '#1a2740');
      if (s.ecran === 'titre') {
        N.texte(ctx, 'LEDGE LEAPER', 400, 200, 48, '#ffd84a');
        N.texte(ctx, 'Press Enter to start', 400, 290, 24);
        return;
      }
      const j = s.j, cam = Math.round(N.clamp(j.x - 300, 0, s.haut.length * T - N.L));
      for (let c = Math.floor(cam / T); c < s.haut.length && c * T < cam + N.L; c++) {
        const y = OY + s.haut[c] * T;
        if (y >= N.H) continue;
        ctx.fillStyle = '#6b4a2b';
        ctx.fillRect(c * T - cam, y, T, N.H - y);
        ctx.fillStyle = '#58b04a';
        ctx.fillRect(c * T - cam, y, T, 8);
      }
      const xd = s.fin * T + 18 - cam, yd = OY + s.haut[s.fin] * T;
      ctx.fillStyle = '#e8e8e8';
      ctx.fillRect(xd, yd - 96, 5, 96);
      ctx.fillStyle = '#35e07a';
      ctx.beginPath();
      ctx.moveTo(xd + 5, yd - 96);
      ctx.lineTo(xd + 47, yd - 80);
      ctx.lineTo(xd + 5, yd - 64);
      ctx.fill();
      for (const e of s.ennemis) {
        if (!e.vivant) continue;
        ctx.fillStyle = '#e04848';
        ctx.fillRect(e.x - cam, e.y, LE, HE);
        ctx.fillStyle = '#fff';
        ctx.fillRect(e.x - cam + (e.v > 0 ? 17 : 5), e.y + 6, 6, 6);
      }
      if (s.ecran === 'fin' || s.invul <= 0 || Math.floor(s.t * 10) % 2) {
        ctx.fillStyle = '#ffd84a';
        ctx.fillRect(j.x - cam, j.y, LJ, HJ);
        ctx.fillStyle = '#222';
        ctx.fillRect(j.x - cam + 15, j.y + 7, 5, 5);
      }
      ctx.fillStyle = 'rgba(0,0,0,.55)';
      ctx.fillRect(0, 0, N.L, 34);
      N.texte(ctx, `Score ${s.score}   Level ${s.niveau}`, 12, 18, 20, '#fff', 'left');
      N.texte(ctx, `Lives ${Math.max(0, s.vies)}`, 788, 18, 20, '#fff', 'right');
      if (s.ecran === 'jeu' && s.pause > 0) N.texte(ctx, `LEVEL ${s.niveau}`, 400, 150, 44, '#35e07a');
      if (s.ecran === 'fin') {
        ctx.fillStyle = 'rgba(0,0,0,.7)';
        ctx.fillRect(0, 170, 800, 150);
        N.texte(ctx, 'OUT OF LIVES', 400, 215, 44, '#ff5d5d');
        N.texte(ctx, 'Press Enter to start over', 400, 280, 24);
      }
    },
  });
})(globalThis);
