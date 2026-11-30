// Logic puzzle: push crates onto marked plots, irreversible moves, R restarts the garden.
(function (G) {
  const N = G.Noyau20;
  const W = 11, H = 9, T = 48, OX = 136, OY = 56;
  const DIRS = [[1, 0], [-1, 0], [0, 1], [0, -1]];
  const cle = (x, y) => y * W + x;

  function connexe(mur) {
    const libres = [];
    for (let k = 0; k < W * H; k++) if (!mur[k]) libres.push(k);
    const vu = new Set([libres[0]]), file = [libres[0]];
    while (file.length) {
      const k = file.pop(), x = k % W, y = Math.floor(k / W);
      for (const [dx, dy] of DIRS) {
        const j = cle(x + dx, y + dy);
        if (!mur[j] && !vu.has(j)) { vu.add(j); file.push(j); }
      }
    }
    return vu.size === libres.length;
  }

  function generer(niveau) {
    for (;;) {
      const mur = Array(W * H).fill(false);
      for (let x = 0; x < W; x++) { mur[cle(x, 0)] = true; mur[cle(x, H - 1)] = true; }
      for (let y = 0; y < H; y++) { mur[cle(0, y)] = true; mur[cle(W - 1, y)] = true; }
      for (let i = 0; i < N.randint(3, 6); i++) mur[cle(N.randint(2, W - 3), N.randint(2, H - 3))] = true;
      if (!connexe(mur)) continue;
      const libres = N.melanger([...Array(W * H).keys()].filter(k => !mur[k]));
      const n = Math.min(3, 1 + Math.floor(niveau / 2));
      const cibles = libres.slice(0, n);
      const caisses = new Set(cibles);
      let joueur = libres[n];
      for (let i = 0; i < 60 + 25 * niveau; i++) {
        const [dx, dy] = N.pick(DIRS);
        const x = joueur % W, y = Math.floor(joueur / W);
        const devant = cle(x + dx, y + dy), derriere = cle(x - dx, y - dy);
        if (mur[devant] || caisses.has(devant)) continue;
        if (caisses.has(derriere) && Math.random() < 0.75) {
          caisses.delete(derriere);
          caisses.add(joueur);
        }
        joueur = devant;
      }
      const hors = [...caisses].filter(k => !cibles.includes(k)).length;
      const ecart = [...caisses].reduce((somme, k) => somme + Math.min(...cibles.map(c =>
        Math.abs(c % W - k % W) + Math.abs(Math.floor(c / W) - Math.floor(k / W)))), 0);
      if (hors >= Math.min(n, 1 + Math.floor(niveau / 3)) && ecart >= Math.min(8, 2 + niveau)) {
        return { mur, cibles, caisses: [...caisses], joueur };
      }
    }
  }

  const surCible = s => s.caisses.filter(k => s.cibles.includes(k)).length;
  const valeur = s => 50 * s.resolus + 10 * surCible(s);

  N.definir('caisses20', {
    init() { return { ecran: 'titre', resolus: 0, resets: 0, coups: 0, niveau: 0, caisses: [], cibles: [] }; },
    charger(s) {
      s.depart = generer(s.niveau);
      this.recommencer(s);
    },
    recommencer(s) {
      Object.assign(s, { mur: s.depart.mur, cibles: s.depart.cibles, caisses: s.depart.caisses.slice(),
        joueur: s.depart.joueur, pause: 0 });
    },
    step(s, inp, dt) {
      const bouton = { x: 320, y: 300, w: 160, h: 56 };
      if (s.ecran === 'titre') {
        if (N.clic(inp, bouton)) { s.ecran = 'jeu'; this.charger(s); }
        return;
      }
      if (s.pause > 0) {
        s.pause -= dt;
        if (s.pause <= 0) { s.niveau += 1; this.charger(s); }
        return;
      }
      if (N.appuye(inp, 'r')) { s.resets += 1; this.recommencer(s); return; }
      const d = N.pas(inp);
      if (!d) return;
      const x = s.joueur % W, y = Math.floor(s.joueur / W);
      const devant = cle(x + d[0], y + d[1]), apres = cle(x + 2 * d[0], y + 2 * d[1]);
      if (s.mur[devant]) return;
      const i = s.caisses.indexOf(devant);
      if (i >= 0) {
        if (s.mur[apres] || s.caisses.includes(apres)) return;
        s.caisses[i] = apres;
      }
      s.joueur = devant;
      s.coups += 1;
      if (surCible(s) === s.cibles.length) { s.resolus += 1; s.pause = 1; }
    },
    lire(s) {
      return N.lecture(s.ecran, s.ecran === 'jeu' ? valeur(s) : 0,
        { solved: s.resolus, resets: s.resets, moves: s.coups, level: s.niveau + 1 });
    },
    draw(ctx, s) {
      N.fond(ctx, '#203a1f');
      if (s.ecran === 'titre') {
        N.texte(ctx, 'CRATE GARDEN', 400, 190, 48, '#f4e1a1');
        N.bouton(ctx, { x: 320, y: 300, w: 160, h: 56 }, 'BEGIN', '#6b8e23');
        return;
      }
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const k = cle(x, y);
          ctx.fillStyle = s.mur[k] ? '#5b4636' : '#7fae5a';
          ctx.fillRect(OX + x * T, OY + y * T, T - 1, T - 1);
          if (s.cibles.includes(k)) {
            ctx.strokeStyle = '#ffef7a';
            ctx.lineWidth = 4;
            ctx.strokeRect(OX + x * T + 8, OY + y * T + 8, T - 17, T - 17);
          }
        }
      }
      for (const k of s.caisses) {
        ctx.fillStyle = s.cibles.includes(k) ? '#e0b040' : '#a8662d';
        ctx.fillRect(OX + (k % W) * T + 5, OY + Math.floor(k / W) * T + 5, T - 11, T - 11);
      }
      N.disque(ctx, OX + (s.joueur % W) * T + T / 2, OY + Math.floor(s.joueur / W) * T + T / 2, 15, '#3050e0');
      N.texte(ctx, `Score ${valeur(s)}   Garden ${s.niveau + 1}   (R: restart)`, 136, 28, 20, '#fff', 'left');
      if (s.pause > 0) N.texte(ctx, 'GARDEN TIDY!', 400, 270, 44, '#fff3a0');
    },
  });
})(globalThis);
