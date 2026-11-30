// Turn-based grid dungeon: keys, locked doors, wandering enemies and stairs down.
(function (G) {
  const N = G.Noyau20;
  const W = 15, H = 9, T = 48, OX = 40, OY = 50;
  const DIRS = [[1, 0], [-1, 0], [0, 1], [0, -1]];
  const cle = (x, y) => y * W + x;

  function labyrinthe() {
    const mur = Array(W * H).fill(true);
    const pile = [[1, 1]];
    mur[cle(1, 1)] = false;
    while (pile.length) {
      const [x, y] = pile[pile.length - 1];
      const voisins = N.melanger(DIRS.slice()).map(([dx, dy]) => [x + 2 * dx, y + 2 * dy, dx, dy])
        .filter(([nx, ny]) => nx > 0 && ny > 0 && nx < W - 1 && ny < H - 1 && mur[cle(nx, ny)]);
      if (!voisins.length) { pile.pop(); continue; }
      const [nx, ny, dx, dy] = voisins[0];
      mur[cle(x + dx, y + dy)] = false;
      mur[cle(nx, ny)] = false;
      pile.push([nx, ny]);
    }
    return mur;
  }

  function parcours(mur, depart, bloque = -1) {
    const d = new Map([[cle(...depart), 0]]), pere = new Map(), file = [depart];
    while (file.length) {
      const [x, y] = file.shift();
      for (const [dx, dy] of DIRS) {
        const nx = x + dx, ny = y + dy, k = cle(nx, ny);
        if (nx < 0 || ny < 0 || nx >= W || ny >= H || mur[k] || k === bloque || d.has(k)) continue;
        d.set(k, d.get(cle(x, y)) + 1);
        pere.set(k, cle(x, y));
        file.push([nx, ny]);
      }
    }
    return { d, pere };
  }

  const xy = k => [k % W, Math.floor(k / W)];

  function niveau(s) {
    const mur = labyrinthe();
    const joueur = [1, 1];
    const { d, pere } = parcours(mur, joueur);
    const loin = [...d.entries()].sort((a, b) => b[1] - a[1]);
    const sortie = loin[0][0];
    const chemin = [];
    for (let k = sortie; k !== cle(...joueur); k = pere.get(k)) chemin.unshift(k);
    const porte = chemin[Math.max(1, Math.floor(chemin.length * 0.6)) - 1];
    const libre = parcours(mur, joueur, porte).d;
    const candidates = [...libre.keys()].filter(k => k !== cle(...joueur) && !chemin.includes(k));
    const clef = candidates.length ? N.pick(candidates) : null;
    const pris = new Set([sortie, porte, clef, cle(...joueur)]);
    const vides = N.melanger([...d.keys()].filter(k => !pris.has(k)));
    const gemmes = new Set(vides.slice(0, 4));
    const ennemis = vides.filter(k => !gemmes.has(k) && d.get(k) > 6).slice(0, Math.min(3, 1 + Math.floor(s.etage / 2)))
      .map(xy);
    Object.assign(s, { mur, joueur, sortie, porte: clef === null ? null : porte, clef, porteCle: false, gemmes,
      ennemis });
  }

  function touche(s) {
    for (const e of s.ennemis) {
      if (e[0] === s.joueur[0] && e[1] === s.joueur[1]) {
        s.pv -= 1;
        const loin = [...parcours(s.mur, s.joueur).d.entries()].filter(([, v]) => v > 6).map(([k]) => k);
        const k = loin.length ? N.pick(loin) : cle(W - 2, H - 2);
        e[0] = xy(k)[0];
        e[1] = xy(k)[1];
      }
    }
  }

  N.definir('donjon20', {
    init() { return { ecran: 'titre', score: 0, morts: 0, runs: [], pv: 0, etage: 1 }; },
    nouvelle(s) {
      Object.assign(s, { ecran: 'jeu', score: 0, pv: 3, etage: 1, tours: 0 });
      niveau(s);
    },
    step(s, inp) {
      if (s.ecran === 'titre') {
        if (inp.pressed.length) this.nouvelle(s);
        return;
      }
      if (s.ecran === 'fin') {
        if (N.appuye(inp, 'Space')) this.nouvelle(s);
        return;
      }
      const d = N.pas(inp);
      if (!d) return;
      const nx = s.joueur[0] + d[0], ny = s.joueur[1] + d[1], k = cle(nx, ny);
      if (s.mur[k]) return;
      if (k === s.porte) {
        if (!s.porteCle) return;
        s.porte = null;
        s.porteCle = false;
      }
      s.joueur = [nx, ny];
      s.tours += 1;
      if (k === s.clef) { s.clef = null; s.porteCle = true; }
      if (s.gemmes.has(k)) { s.gemmes.delete(k); s.score += 1; }
      if (k === s.sortie) {
        s.score += 10;
        s.etage += 1;
        niveau(s);
        return;
      }
      touche(s);
      for (const e of s.ennemis) {
        const pas = DIRS.map(([dx, dy]) => [e[0] + dx, e[1] + dy])
          .filter(([x, y]) => !s.mur[cle(x, y)] && cle(x, y) !== s.porte);
        const proche = Math.abs(e[0] - s.joueur[0]) + Math.abs(e[1] - s.joueur[1]) <= 3;
        if (!pas.length) continue;
        const choix = proche && Math.random() < 0.7
          ? pas.sort((a, b) => Math.abs(a[0] - s.joueur[0]) + Math.abs(a[1] - s.joueur[1])
            - Math.abs(b[0] - s.joueur[0]) - Math.abs(b[1] - s.joueur[1]))[0]
          : N.pick(pas);
        e[0] = choix[0];
        e[1] = choix[1];
      }
      touche(s);
      if (s.pv <= 0) {
        s.ecran = 'fin';
        s.morts += 1;
        s.runs.push(s.score);
      }
    },
    lire(s) {
      return N.lecture(s.ecran, s.score, { deaths: s.morts, runs: s.runs.slice(-30), lives: s.pv, floor: s.etage });
    },
    draw(ctx, s) {
      N.fond(ctx, '#15121c');
      if (s.ecran === 'titre') {
        N.texte(ctx, 'CRYPT KEYS', 400, 200, 48, '#e8c170');
        N.texte(ctx, 'Press any key to enter', 400, 290, 24);
        return;
      }
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          ctx.fillStyle = s.mur[cle(x, y)] ? '#4a4458' : '#262033';
          ctx.fillRect(OX + x * T, OY + y * T, T - 1, T - 1);
        }
      }
      const case_ = (k, couleur, marge = 10) => {
        const [x, y] = xy(k);
        ctx.fillStyle = couleur;
        ctx.fillRect(OX + x * T + marge, OY + y * T + marge, T - 2 * marge, T - 2 * marge);
      };
      case_(s.sortie, '#7a5cff', 4);
      N.texte(ctx, '>', OX + xy(s.sortie)[0] * T + T / 2, OY + xy(s.sortie)[1] * T + T / 2, 26);
      if (s.porte !== null) case_(s.porte, '#d8a21a', 2);
      if (s.clef !== null) case_(s.clef, '#ffe24a', 16);
      for (const g of s.gemmes) case_(g, '#41e0d0', 17);
      for (const e of s.ennemis) N.disque(ctx, OX + e[0] * T + T / 2, OY + e[1] * T + T / 2, 15, '#e04848');
      N.disque(ctx, OX + s.joueur[0] * T + T / 2, OY + s.joueur[1] * T + T / 2, 16, '#f2f2f2');
      N.texte(ctx, `Score ${s.score}   Depth ${s.etage}   Health ${Math.max(0, s.pv)}${s.porteCle ? '   [key]' : ''}`,
        40, 25, 20, '#fff', 'left');
      if (s.ecran === 'fin') {
        ctx.fillStyle = 'rgba(0,0,0,.7)';
        ctx.fillRect(0, 170, 800, 150);
        N.texte(ctx, 'YOU FELL', 400, 215, 44, '#ff5d5d');
        N.texte(ctx, 'Press Space to descend again', 400, 280, 24);
      }
    },
  });
})(globalThis);
