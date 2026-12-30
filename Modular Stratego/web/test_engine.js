// Replays games recorded from the Python environment in the browser engine of play.html and
// checks legal moves, action indices, observation planes and results ply by ply.
//     node web/test_engine.js <games.json> [views.json]
// With a second path it also writes the view of the side to move at every ply (Game.playerView), which
// the Python test feeds to the search server's reader.
// Run by test/test_web_engine.py.
'use strict';
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const html = fs.readFileSync(path.join(__dirname, 'play.html'), 'utf8');
const src = /<script id="engine">([\s\S]*?)<\/script>/.exec(html)[1];
const ctx = { globalThis: {} };
vm.createContext(ctx);
vm.runInContext(src, ctx);
const E = ctx.globalThis.StrategoEngine;

const games = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const key = (m) => `${m[0][0]},${m[0][1]}>${m[1][0]},${m[1][1]}`;
const fail = (msg) => { console.error(msg); process.exit(1); };

function digest(obs) {
  const nz = [];
  // planes 0-31 but the counters 28-29 (compared as values below, as are the outlook planes 32-40)
  for (let i = 0; i < 32 * 100; i++) if (obs[i] !== 0 && (i < 28 * 100 || i >= 30 * 100)) nz.push(i);
  return { nz, noBattle: obs[28 * 100], progress: obs[29 * 100], outlook: Array.from(obs.slice(32 * 100, E.OBS_PLANES * 100)) };
}

let plies = 0;
const views = [];
games.forEach((g, gi) => {
  const game = new E.Game({ maxTurns: g.max_turns, noBattleLimit: g.no_battle }).reset(g.p1, g.p2, g.start);
  g.plies.forEach((p, pi) => {
    const where = `game ${gi} ply ${pi}`;
    if (game.current !== p.player) fail(`${where}: side to move ${game.current} != ${p.player}`);
    const legal = game.legalMoves(game.current).map(key).sort();
    const want = p.legal.map(key).sort();
    if (JSON.stringify(legal) !== JSON.stringify(want)) fail(`${where}: legal moves differ\n js ${legal}\n py ${want}`);
    const idx = p.legal.map((m) => E.encodeMove(m, p.player)).sort((a, b) => a - b);
    if (JSON.stringify(idx) !== JSON.stringify(p.indices)) fail(`${where}: action indices differ`);
    p.legal.forEach((m) => {
      if (key(E.decodeAction(E.encodeMove(m, p.player), p.player)) !== key(m)) fail(`${where}: decode(encode) != move`);
    });
    const d = digest(game.observation(p.player));
    if (JSON.stringify(d.nz) !== JSON.stringify(p.obs_nonzero)) fail(`${where}: observation planes differ`);
    if (Math.abs(d.noBattle - p.no_battle_plane) > 1e-6 || Math.abs(d.progress - p.progress_plane) > 1e-6) fail(`${where}: counter planes differ`);
    const bad = d.outlook.findIndex((v, i) => Math.abs(v - p.outlook[i]) > 1e-4);
    if (bad >= 0) fail(`${where}: outlook plane ${32 + Math.floor(bad / 100)} square ${bad % 100}: js ${d.outlook[bad]} py ${p.outlook[bad]}`);
    if (p.extra) {
      const ext = game.observation(p.player, E.EXT_PLANES);
      const e = p.extra.findIndex((v, i) => Math.abs(v - ext[41 * 100 + i]) > 1e-4);
      if (e >= 0) fail(`${where}: extra plane ${41 + Math.floor(e / 100)} square ${e % 100}: js ${ext[41 * 100 + e]} py ${p.extra[e]}`);
      const base = game.observation(p.player);
      for (let i = 0; i < 41 * 100; i++) if (ext[i] !== base[i]) fail(`${where}: the first 41 planes change with 59`);
    }
    views.push(game.playerView(p.player));
    game.step(p.move);
    plies++;
  });
  if (!game.over) fail(`game ${gi}: not over after the recorded plies`);
  if (game.winner !== g.winner || game.winType !== g.win_type) fail(`game ${gi}: result ${game.winner}/${game.winType} != ${g.winner}/${g.win_type}`);
});
if (process.argv[3]) fs.writeFileSync(process.argv[3], JSON.stringify(views));
console.log(`ok ${games.length} games, ${plies} plies`);
