// Room exploration, one room per screen: switches open a gate in another room, traps guard the way to the exit.
(function (G) {
  const N = G.Noyau20;
  const GX = 4, GY = 3, X0 = 40, Y0 = 70, X1 = 760, Y1 = 470, R = 12, VITESSE = 190, DEMI = 45;
  const COTES = { est: [1, 0], ouest: [-1, 0], sud: [0, 1], nord: [0, -1] };
  const OPPOSE = { est: 'ouest', ouest: 'est', sud: 'nord', nord: 'sud' };
  const CENTRES = { est: [X1, 270], ouest: [X0, 270], sud: [400, Y1], nord: [400, Y0] };
  const SEUILS = Object.values(CENTRES)
    .map(([x, y]) => ({ x: N.clamp(x, X0 + R, X1 - R), y: N.clamp(y, Y0 + R, Y1 - R) }));
  const GRILLES = [['#e0a030', 'amber'], ['#c05cff', 'violet'], ['#3fd0ff', 'cyan']];
  const SOLS = ['#1f2f4a', '#3a2248', '#1d3f38', '#47321c', '#402033', '#1c3a4a', '#3f3f1c', '#25402a', '#4a2530',
    '#232a52', '#40351f', '#1f4046'];

  // Local generator: a maze depends only on the seed and its number, so a new run replays the same mazes.
  function alea(graine) {
    let e = graine >>> 0;
    return () => {
      e = (e + 0x6D2B79F5) >>> 0;
      let v = Math.imul(e ^ (e >>> 15), e | 1);
      v ^= v + Math.imul(v ^ (v >>> 7), v | 61);
      return ((v ^ (v >>> 14)) >>> 0) / 4294967296;
    };
  }

  // Distance from a point to a rectangle.
  const ecart = (p, o) => Math.hypot(Math.max(o.x - p.x, 0, p.x - o.x - o.w),
    Math.max(o.y - p.y, 0, p.y - o.y - o.h));
  // Distance from a point to the lane a moving trap sweeps.
  const voie = (p, t) => (t.horizontal ? Math.hypot(Math.max(t.a - p.x, 0, p.x - t.b), p.y - t.y)
    : Math.hypot(p.x - t.x, Math.max(t.a - p.y, 0, p.y - t.b)));

  // A random tree of rooms on the grid, grown mostly from the last room so that paths run deep.
  function arbre(r, n) {
    const salles = [{ cx: Math.floor(r() * GX), cy: Math.floor(r() * GY), portes: {}, pere: -1, rang: 0 }];
    const prises = new Set([salles[0].cy * GX + salles[0].cx]);
    while (salles.length < n) {
      const i = r() < 0.6 ? salles.length - 1 : Math.floor(r() * salles.length);
      const nom = Object.keys(COTES)[Math.floor(r() * 4)];
      const cx = salles[i].cx + COTES[nom][0], cy = salles[i].cy + COTES[nom][1];
      if (cx < 0 || cy < 0 || cx >= GX || cy >= GY || prises.has(cy * GX + cx)) continue;
      prises.add(cy * GX + cx);
      salles[i].portes[nom] = { vers: salles.length, verrou: null };
      salles.push({ cx, cy, portes: { [OPPOSE[nom]]: { vers: i, verrou: null } }, pere: i,
        rang: salles[i].rang + 1 });
    }
    return salles;
  }

  // Pillars and spike tiles stay apart and off the walls, so the free floor of a room is always connected.
  function meubler(r, salle, etage, depart) {
    const ent = (a, b) => a + Math.floor(r() * (b - a + 1));
    const obstacles = [], rondes = [];
    const poser = (w, h, pique) => {
      for (let k = 0; k < 40; k++) {
        const o = { x: ent(X0 + 80, X1 - 80 - w), y: ent(Y0 + 80, Y1 - 80 - h), w, h, pique };
        if (obstacles.every(p => o.x > p.x + p.w + 56 || p.x > o.x + o.w + 56 || o.y > p.y + p.h + 56
          || p.y > o.y + o.h + 56)) {
          obstacles.push(o);
          return;
        }
      }
    };
    for (let k = ent(1, 3); k > 0; k--) poser(ent(50, 120), ent(40, 90), false);
    for (let k = depart ? 0 : ent(1, Math.min(3, 1 + etage)); k > 0; k--) poser(30, 30, true);
    for (let k = depart ? 0 : ent(1, Math.min(3, 1 + etage)), essais = 0; k > 0 && essais < 60; essais++) {
      const horizontal = r() < 0.5, p = { x: ent(X0 + 30, X1 - 30), y: ent(Y0 + 30, Y1 - 30) };
      let a = (horizontal ? X0 : Y0) + 24, b = (horizontal ? X1 : Y1) - 24, dedans = false;
      for (const o of obstacles) {
        const [o0, o1, c0, c1] = horizontal ? [o.x, o.x + o.w, o.y, o.y + o.h] : [o.y, o.y + o.h, o.x, o.x + o.w];
        const c = horizontal ? p.y : p.x, q = horizontal ? p.x : p.y;
        if (c <= c0 - 22 || c >= c1 + 22) continue;
        if (o1 + 22 <= q) a = Math.max(a, o1 + 22);
        else if (o0 - 22 >= q) b = Math.min(b, o0 - 22);
        else dedans = true;
      }
      const t = { x: p.x, y: p.y, horizontal, a, b,
        v: (r() < 0.5 ? -1 : 1) * (70 + 15 * Math.min(etage, 4) + 30 * r()) };
      if (dedans || b - a < 140 || SEUILS.some(d => voie(d, t) < 80)) continue;
      rondes.push(t);
      k--;
    }
    Object.assign(salle, { obstacles, rondes, inter: null, sortie: null, vue: depart });
    // A free spot for the start, a switch or the exit: off the obstacles, the doorways and the trap lanes.
    return (autres = []) => {
      for (let k = 0; k < 200; k++) {
        const p = k ? { x: ent(X0 + 40, X1 - 40), y: ent(Y0 + 40, Y1 - 40) } : { x: 400, y: 270 };
        if (obstacles.every(o => ecart(p, o) > 34) && SEUILS.every(d => N.dist(p, d) > 120)
          && autres.every(q => N.dist(p, q) > 120) && (k > 150 || rondes.every(t => voie(p, t) > 45))) return p;
      }
      return { x: X0 + 50, y: Y0 + 50 };
    };
  }

  // Gates lie on the way to the exit; each switch sits in a room reachable before its gate, never beside it.
  function etage(s) {
    const r = alea(s.graine + 104729 * s.etage);
    const n = Math.min(GX * GY, 6 + 2 * s.etage);
    let salles = null, chemin = null;
    for (let essai = 0; essai < 40 && (!chemin || chemin.length < 5); essai++) {
      salles = arbre(r, n);
      let fin = 0;
      salles.forEach((p, i) => { if (p.rang > salles[fin].rang) fin = i; });
      chemin = [];
      for (let i = fin; i >= 0; i = salles[i].pere) chemin.unshift(i);
    }
    const points = salles.map((p, i) => meubler(r, p, s.etage, i === 0));
    const nb = Math.max(0, Math.min(chemin.length - 2, s.etage === 1 ? 2 : 3));
    const rangs = new Set(nb ? [chemin.length - 2] : []);
    while (rangs.size < nb) rangs.add(1 + Math.floor(r() * (chemin.length - 2)));
    const ordre = [...rangs].sort((a, b) => a - b), verrous = [];
    const sous = (i, racine) => {
      for (; i >= 0; i = salles[i].pere) if (i === racine) return true;
      return false;
    };
    ordre.forEach((rang, v) => {
      const a = chemin[rang], b = chemin[rang + 1], avant = v ? chemin[ordre[v - 1] + 1] : 0;
      const nom = Object.keys(salles[a].portes).find(k => salles[a].portes[k].vers === b);
      salles[a].portes[nom].verrou = v;
      salles[b].portes[OPPOSE[nom]].verrou = v;
      // Preferred: a side room that only the previous gate made reachable, then any side room, then the path.
      const libres = salles.map((p, i) => i).filter(i => i !== a && !sous(i, b) && !salles[i].inter);
      const classes = [libres.filter(i => i && !chemin.includes(i) && sous(i, avant)),
        libres.filter(i => i && !chemin.includes(i)), libres.filter(i => i), libres];
      const choix = classes.find(c => c.length);
      const i = choix[Math.floor(r() * choix.length)];
      salles[i].inter = { ...points[i](), verrou: v, actif: false };
      verrous.push({ ouvert: false, salle: a });
    });
    const fin = chemin[chemin.length - 1];
    salles[fin].sortie = points[fin]();
    const debut = points[0](salles[0].inter ? [salles[0].inter] : []);
    Object.assign(s, { salles, verrous, ici: 0, x: debut.x, y: debut.y, vues: 0, actifs: 0 });
  }

  function libre(s, x, y) {
    const salle = s.salles[s.ici];
    if (x >= X0 + R && x <= X1 - R && y >= Y0 + R && y <= Y1 - R) {
      return !salle.obstacles.some(o => !o.pique && x > o.x - R && x < o.x + o.w + R && y > o.y - R
        && y < o.y + o.h + R);
    }
    return Object.entries(salle.portes).some(([nom, p]) => {
      if (p.verrou !== null && !s.verrous[p.verrou].ouvert) return false;
      const [cx, cy] = CENTRES[nom], large = COTES[nom][0] ? [40 + R, DEMI - R] : [DEMI - R, 40 + R];
      return Math.abs(x - cx) <= large[0] && Math.abs(y - cy) <= large[1];
    });
  }

  function dire(s, message) {
    s.message = message;
    s.tMessage = 4;
  }

  N.definir('salles22', {
    init() {
      return { ecran: 'titre', score: 0, morts: 0, runs: [], vies: 0, etage: 0, sorties: 0,
        graine: Math.floor(Math.random() * 2147483648) };
    },
    nouvelle(s) {
      Object.assign(s, { ecran: 'jeu', score: 0, vies: 3, etage: 1, sorties: 0, invul: 0, t: 0, message: '',
        tMessage: 0 });
      etage(s);
    },
    libre,
    step(s, inp, dt) {
      if (s.ecran !== 'jeu') {
        if (N.appuye(inp, 'Space')) this.nouvelle(s);
        return;
      }
      s.t += dt;
      s.tMessage -= dt;
      s.invul -= dt;
      const [dx, dy] = N.axes(inp);
      if (dx && libre(s, s.x + dx * VITESSE * dt, s.y)) s.x += dx * VITESSE * dt;
      if (dy && libre(s, s.x, s.y + dy * VITESSE * dt)) s.y += dy * VITESSE * dt;
      for (const [nom, p] of Object.entries(s.salles[s.ici].portes)) {
        const [cx, cy] = CENTRES[nom], [ax, ay] = COTES[nom];
        if ((s.x - cx) * ax + (s.y - cy) * ay <= 10) continue;
        const [ox, oy] = CENTRES[OPPOSE[nom]];
        s.ici = p.vers;
        if (ax) s.x = ox + ax * (R + 2); else s.y = oy + ay * (R + 2);
        if (!s.salles[s.ici].vue) {
          s.salles[s.ici].vue = true;
          s.vues += 1;
          s.score += 10;
        }
        break;
      }
      const salle = s.salles[s.ici];
      for (const t of salle.rondes) {
        const axe = t.horizontal ? 'x' : 'y';
        t[axe] += t.v * dt;
        if (t[axe] < t.a || t[axe] > t.b) {
          t[axe] = N.clamp(t[axe], t.a, t.b);
          t.v = -t.v;
        }
      }
      if (salle.inter && !salle.inter.actif && N.dist(salle.inter, s) < 26) {
        salle.inter.actif = true;
        s.verrous[salle.inter.verrou].ouvert = true;
        s.actifs += 1;
        s.score += 30;
        dire(s, `The ${GRILLES[salle.inter.verrou][1]} gate opened in another room`);
      }
      if (salle.sortie && N.dist(salle.sortie, s) < 26) {
        s.score += 100;
        s.sorties += 1;
        s.etage += 1;
        etage(s);
        dire(s, 'A new maze begins');
        return;
      }
      if (s.invul <= 0 && (salle.rondes.some(t => N.dist(t, s) < 22)
        || salle.obstacles.some(o => o.pique && ecart(s, o) < R - 3))) {
        s.vies -= 1;
        s.invul = 1.5;
        if (s.vies <= 0) {
          s.ecran = 'fin';
          s.morts += 1;
          s.runs.push(s.score);
        }
      }
    },
    lire(s) {
      return N.lecture(s.ecran, s.score, { deaths: s.morts, runs: s.runs.slice(-30), lives: s.vies, maze: s.etage,
        rooms: s.vues || 0, switches: s.actifs || 0, exits: s.sorties });
    },
    draw(ctx, s) {
      N.fond(ctx, '#0d0f14');
      if (s.ecran === 'titre') {
        N.texte(ctx, 'GATEWORKS', 400, 200, 48, '#c9a2ff');
        N.texte(ctx, 'Press Space to enter', 400, 290, 24);
        return;
      }
      const salle = s.salles[s.ici], ouvert = p => p.verrou === null || s.verrous[p.verrou].ouvert;
      ctx.fillStyle = '#596275';
      ctx.fillRect(X0 - 30, Y0 - 30, X1 - X0 + 60, Y1 - Y0 + 60);
      ctx.fillStyle = SOLS[salle.cy * GX + salle.cx];
      ctx.fillRect(X0, Y0, X1 - X0, Y1 - Y0);
      for (const [nom, p] of Object.entries(salle.portes)) {
        const [cx, cy] = CENTRES[nom], r = COTES[nom][0] ? { x: cx - 30, y: cy - DEMI, w: 60, h: 2 * DEMI }
          : { x: cx - DEMI, y: cy - 30, w: 2 * DEMI, h: 60 };
        ctx.fillStyle = SOLS[salle.cy * GX + salle.cx];
        ctx.fillRect(r.x, r.y, r.w, r.h);
        if (ouvert(p)) continue;
        ctx.fillStyle = GRILLES[p.verrou][0];
        for (let k = 0; k < 5; k++) {
          if (COTES[nom][0]) ctx.fillRect(cx - 8, cy - DEMI + 4 + k * 18, 16, 10);
          else ctx.fillRect(cx - DEMI + 4 + k * 18, cy - 8, 10, 16);
        }
      }
      for (const o of salle.obstacles) {
        ctx.fillStyle = o.pique ? '#5a1f1f' : '#7d8799';
        ctx.fillRect(o.x, o.y, o.w, o.h);
        if (!o.pique) continue;
        ctx.fillStyle = '#ff3d3d';
        for (let k = 0; k < 3; k++) {
          ctx.beginPath();
          ctx.moveTo(o.x + 5 + k * 10, o.y + 4);
          ctx.lineTo(o.x + k * 10, o.y + 26);
          ctx.lineTo(o.x + 10 + k * 10, o.y + 26);
          ctx.fill();
        }
      }
      if (salle.inter) {
        N.disque(ctx, salle.inter.x, salle.inter.y, 20, salle.inter.actif ? '#444a55' : '#fff');
        N.disque(ctx, salle.inter.x, salle.inter.y, 15, GRILLES[salle.inter.verrou][0]);
        if (salle.inter.actif) N.disque(ctx, salle.inter.x, salle.inter.y, 9, '#444a55');
      }
      if (salle.sortie) {
        N.disque(ctx, salle.sortie.x, salle.sortie.y, 24, '#35e07a');
        N.disque(ctx, salle.sortie.x, salle.sortie.y, 16, '#0d0f14');
        N.texte(ctx, 'EXIT', salle.sortie.x, salle.sortie.y - 36, 16, '#35e07a');
      }
      for (const t of salle.rondes) {
        N.disque(ctx, t.x, t.y, 13, '#ff7a1a');
        N.disque(ctx, t.x, t.y, 6, '#fff2a8');
      }
      if (s.ecran === 'fin' || s.invul <= 0 || Math.floor(s.t * 10) % 2) N.disque(ctx, s.x, s.y, R, '#f2f2f2');
      N.texte(ctx, `Score ${s.score}   Maze ${s.etage}   Room ${'ABCD'[salle.cx]}${salle.cy + 1}`, 12, 18, 20, '#fff',
        'left');
      N.texte(ctx, `Lives ${Math.max(0, s.vies)}`, 788, 18, 20, '#fff', 'right');
      if (s.tMessage > 0) N.texte(ctx, s.message, 540, 18, 15, '#ffe680');
      if (s.ecran === 'fin') {
        ctx.fillStyle = 'rgba(0,0,0,.7)';
        ctx.fillRect(0, 170, 800, 150);
        N.texte(ctx, 'LOST IN THE MAZE', 400, 215, 44, '#ff5d5d');
        N.texte(ctx, 'Press Space to start again', 400, 280, 24);
      }
    },
  });
})(globalThis);
