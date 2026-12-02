import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';

// Nonogram solver: exact line solving by DP over block placements, constraint
// propagation to a fixed point, then search. At each node it branches on the
// most constrained line (fewest completions), row or column, and assigns it a
// whole placement sampled from a distribution weighted by the crossing lines'
// marginal fill probabilities (belief propagation): a placement is likely
// only if every crossing line also thinks those cells should be filled.
// Uniform row sampling was measured at 0/200 survivors on the 44x43 practice
// puzzle, so unguided sampling cannot work here. Several deterministic
// restarts (fresh PRNG seed) are tried within the budget.
// Grid cells: 0 unknown, 1 empty, 2.

const START = Date.now();
const WALL = 40000;
const DEADLINE = START + WALL;
const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const MAXN = 71; // lines are at most 70 long; stride for scratch tables

// ---------- deterministic PRNG (mulberry32) ----------
function hashSeed(nums) {
  let h = 2166136261;
  for (const v of nums) { h ^= v + 0x9e3779b9; h = Math.imul(h, 16777619); }
  return h >>> 0;
}
function makeRng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------- scratch buffers (reused, no per-call allocation) ----------
const SB = {
  pref: new Uint8Array(MAXN * MAXN),
  suf: new Uint8Array(MAXN * MAXN),
  cntF: new Float64Array(MAXN * MAXN),
  cntB: new Float64Array(MAXN * MAXN),
  emptyPref: new Int32Array(MAXN),
  fillable: new Int32Array(MAXN),
  out: new Int8Array(MAXN),
  wB: new Float64Array(MAXN * MAXN),
  bwT: new Float64Array(MAXN * MAXN),
  fw: new Float64Array(MAXN),
};

// ---------- line solver ----------
// Returns SB.out (forced values: 0 unknown, 1 empty, 2 filled) or null on
// contradiction. cells is an Int8Array of length n; clue is number[].
function lineForced(cells, n, clue) {
  const k = clue.length;
  const { pref, suf, emptyPref, fillable, out } = SB;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === 1 ? 1 : 0);
  const rangeEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
  // pref[i][j]: first i blocks fit in cells[0..j), cell j-1 empty (or j==0)
  for (let i = 0; i <= k; i++) pref[i * MAXN] = i === 0 ? 1 : 0;
  for (let j = 1; j <= n; j++) pref[j] = (pref[j - 1] && cells[j - 1] !== 2) ? 1 : 0;
  for (let i = 1; i <= k; i++) {
    const len = clue[i - 1];
    const row = i * MAXN, prev = (i - 1) * MAXN;
    for (let j = 1; j <= n; j++) {
      let v = (pref[row + j - 1] && cells[j - 1] !== 2) ? 1 : 0;
      if (!v) {
        const s = j - len;
        if (s >= 0 && rangeEmpty(s, j)) {
          if (s === 0) { if (i === 1) v = 1; }
          else if (pref[prev + s - 1] && cells[s - 1] !== 2) v = 1;
        }
      }
      pref[row + j] = v;
    }
  }
  // suf[i][j]: blocks i..k-1 fit in cells[j..n), cell j empty (or j==n)
  for (let i = 0; i <= k; i++) suf[i * MAXN + n] = i === k ? 1 : 0;
  for (let j = n - 1; j >= 0; j--) suf[k * MAXN + j] = (suf[k * MAXN + j + 1] && cells[j] !== 2) ? 1 : 0;
  for (let i = k - 1; i >= 0; i--) {
    const len = clue[i];
    const row = i * MAXN, next = (i + 1) * MAXN;
    for (let j = n - 1; j >= 0; j--) {
      let v = (suf[row + j + 1] && cells[j] !== 2) ? 1 : 0;
      if (!v) {
        const e = j + len;
        if (e <= n && rangeEmpty(j, e)) {
          if (e === n) { if (i === k - 1) v = 1; }
          else if (suf[next + e + 1] && cells[e] !== 2) v = 1;
        }
      }
      suf[row + j] = v;
    }
  }
  if (!pref[k * MAXN + n]) return null;
  for (let i = 0; i <= n; i++) fillable[i] = 0;
  for (let i = 0; i < k; i++) {
    const len = clue[i];
    const prow = i * MAXN, srow = (i + 1) * MAXN;
    for (let s = 0; s + len <= n; s++) {
      if (!rangeEmpty(s, s + len)) continue;
      const preOK = s === 0 ? (i === 0) : (pref[prow + s - 1] && cells[s - 1] !== 2);
      if (!preOK) continue;
      const e = s + len;
      const sufOK = e === n ? (i === k - 1) : (suf[srow + e + 1] && cells[e] !== 2);
      if (!sufOK) continue;
      fillable[s]++; fillable[e]--;
    }
  }
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += fillable[p];
    const canFill = run > 0;
    let canEmpty = false;
    for (let i = 0; i <= k; i++) if (pref[i * MAXN + p] && suf[i * MAXN + p + 1]) { canEmpty = true; break; }
    if (!canFill && !canEmpty) return null;
    if (canFill && !canEmpty) out[p] = 2;
    else if (canEmpty && !canFill) out[p] = 1;
    else out[p] = 0;
  }
  return out;
}

// Build forward/backward completion-count tables (capped at 1e15) in SB.
// Returns the total number of completions (0 when the line is impossible).
function buildCounts(cells, n, clue) {
  const k = clue.length;
  const { cntF, cntB, emptyPref } = SB;
  const CAP = 1e15;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === 1 ? 1 : 0);
  for (let i = 0; i <= k; i++) cntF[i * MAXN] = i === 0 ? 1 : 0;
  for (let j = 1; j <= n; j++) cntF[j] = cells[j - 1] !== 2 ? cntF[j - 1] : 0;
  for (let i = 1; i <= k; i++) {
    const len = clue[i - 1];
    const row = i * MAXN, prev = (i - 1) * MAXN;
    for (let j = 1; j <= n; j++) {
      let v = cells[j - 1] !== 2 ? cntF[row + j - 1] : 0;
      const s = j - len;
      if (s >= 0 && emptyPref[j] - emptyPref[s] === 0) {
        if (s === 0) { if (i === 1) v += 1; }
        else if (cells[s - 1] !== 2) v += cntF[prev + s - 1];
      }
      cntF[row + j] = v > CAP ? CAP : v;
    }
  }
  const total = cntF[k * MAXN + n];
  if (total === 0) return 0;
  for (let i = 0; i <= k; i++) cntB[i * MAXN + n] = i === k ? 1 : 0;
  for (let j = n - 1; j >= 0; j--) cntB[k * MAXN + j] = cells[j] !== 2 ? cntB[k * MAXN + j + 1] : 0;
  for (let i = k - 1; i >= 0; i--) {
    const len = clue[i];
    const row = i * MAXN, next = (i + 1) * MAXN;
    for (let j = n - 1; j >= 0; j--) {
      let v = cells[j] !== 2 ? cntB[row + j + 1] : 0;
      const e = j + len;
      if (e <= n && emptyPref[e] - emptyPref[j] === 0) {
        if (e === n) { if (i === k - 1) v += 1; }
        else if (cells[e] !== 2) v += cntB[next + e + 1];
      }
      cntB[row + j] = v > CAP ? CAP : v;
    }
  }
  return total;
}

// Sample one completion uniformly at random (rng), as an array of filled
// positions. Returns null when the line has no completion.
function lineSample(cells, n, clue, rng) {
  const k = clue.length;
  const { cntF, cntB, emptyPref } = SB;
  const total = buildCounts(cells, n, clue);
  if (total === 0) return null;
  const filled = [];
  let pos = 0;
  for (let i = 0; i < k; i++) {
    const len = clue[i];
    let rest = 0;
    for (let j = i + 1; j < k; j++) rest += clue[j] + 1;
    const starts = [];
    let tot = 0;
    for (let s = pos; s + len + rest <= n; s++) {
      if (emptyPref[s + len] - emptyPref[s] !== 0) continue;
      let bad = false;
      for (let p = pos; p < s; p++) if (cells[p] === 2) { bad = true; break; }
      if (bad) continue;
      const pre = s === 0 ? (i === 0 ? 1 : 0) : (cells[s - 1] !== 2 ? cntF[i * MAXN + s - 1] : 0);
      if (!pre) continue;
      const e = s + len;
      const sufW = e === n ? (i === k - 1 ? 1 : 0) : (cells[e] !== 2 ? cntB[(i + 1) * MAXN + e + 1] : 0);
      const wgt = pre * sufW;
      if (wgt > 0) { starts.push([s, wgt]); tot += wgt; }
    }
    if (!starts.length) return null;
    let r = rng() * tot;
    let s = starts[starts.length - 1][0];
    for (const [st, wgt] of starts) { r -= wgt; if (r <= 0) { s = st; break; } }
    for (let p = s; p < s + len; p++) filled.push(p);
    pos = s + len + 1;
  }
  return filled;
}

// ---------- column marginals ----------
// For one row y, the marginal P(cell (x,y) filled) under each column's
// completions, given the current grid. Returns Float64Array(w), or null if
// some column is impossible.
function rowMarginals(w, h, colClues, g, y) {
  const out = new Float64Array(w);
  const cells = new Int8Array(MAXN);
  for (let x = 0; x < w; x++) {
    for (let yy = 0; yy < h; yy++) cells[yy] = g[yy * w + x];
    const total = buildCounts(cells, h, colClues[x]);
    if (total === 0) return null;
    const { cntF, cntB, emptyPref } = SB;
    const k = colClues[x].length;
    let sum = 0;
    for (let i = 0; i < k; i++) {
      const len = colClues[x][i];
      const sLo = Math.max(0, y - len + 1), sHi = Math.min(y, h - len);
      for (let s = sLo; s <= sHi; s++) {
        if (emptyPref[s + len] - emptyPref[s] !== 0) continue;
        const pre = s === 0 ? (i === 0 ? 1 : 0) : (cells[s - 1] !== 2 ? cntF[i * MAXN + s - 1] : 0);
        if (!pre) continue;
        const e = s + len;
        const suf = e === h ? (i === k - 1 ? 1 : 0) : (cells[e] !== 2 ? cntB[(i + 1) * MAXN + e + 1] : 0);
        sum += pre * suf;
      }
    }
    out[x] = sum / total;
  }
  return out;
}

// For one column x, the marginal P(cell (x,y) filled) under each row's
// completions, given the current grid. The transpose of rowMarginals.
// Returns Float64Array(h), or null if some row is impossible.
function colMarginals(w, h, rowClues, g, x) {
  const out = new Float64Array(h);
  const cells = new Int8Array(MAXN);
  for (let y = 0; y < h; y++) {
    for (let xx = 0; xx < w; xx++) cells[xx] = g[y * w + xx];
    const total = buildCounts(cells, w, rowClues[y]);
    if (total === 0) return null;
    const { cntF, cntB, emptyPref } = SB;
    const k = rowClues[y].length;
    let sum = 0;
    for (let i = 0; i < k; i++) {
      const len = rowClues[y][i];
      const sLo = Math.max(0, x - len + 1), sHi = Math.min(x, w - len);
      for (let s = sLo; s <= sHi; s++) {
        if (emptyPref[s + len] - emptyPref[s] !== 0) continue;
        const pre = s === 0 ? (i === 0 ? 1 : 0) : (cells[s - 1] !== 2 ? cntF[i * MAXN + s - 1] : 0);
        if (!pre) continue;
        const e = s + len;
        const suf = e === w ? (i === k - 1 ? 1 : 0) : (cells[e] !== 2 ? cntB[(i + 1) * MAXN + e + 1] : 0);
        sum += pre * suf;
      }
    }
    out[y] = sum / total;
  }
  return out;
}

// Enumerate all completions of a line (as arrays of filled positions), up to
// cap, in lexicographic order of block starts. Used when a line has few
// completions so the search can try every one instead of sampling.
function linePlacements(cells, n, clue, cap) {
  const out = [];
  const k = clue.length;
  const starts = new Array(k);
  const rec = (bi, pos) => {
    if (out.length >= cap) return;
    if (bi === k) {
      for (let p = pos; p < n; p++) if (cells[p] === 2) return;
      const filled = [];
      for (let i = 0; i < k; i++) {
        for (let p = starts[i]; p < starts[i] + clue[i]; p++) filled.push(p);
      }
      out.push(filled);
      return;
    }
    const len = clue[bi];
    let rest = 0;
    for (let i = bi + 1; i < k; i++) rest += clue[i] + 1;
    for (let s = pos; s + len + rest <= n; s++) {
      let ok = true;
      for (let p = s; p < s + len; p++) if (cells[p] === 1) { ok = false; break; }
      if (!ok) continue;
      for (let p = pos; p < s; p++) if (cells[p] === 2) { ok = false; break; }
      if (!ok) continue;
      starts[bi] = s;
      rec(bi + 1, s + len + 1);
      if (out.length >= cap) return;
    }
  };
  rec(0, 0);
  return out;
}

// ---------- weighted row sampling ----------
// Build the backward weighted table SB.wB for a row: wB[i][j] is the total
// weight of placing blocks i..k-1 in cells [j, n), where a filled cell p
// weighs fw[p] and an empty cell weighs 1 - fw[p]. fw is copied to SB.fw.
// Block weights are precomputed into SB.bwT (a prefix-product ratio would
// give 0/0 = NaN when a zero weight sits before the block). Returns the
// total weight (0 when the row has no completion).
function weightedTables(cells, n, clue, fw) {
  const k = clue.length;
  const { wB, bwT, emptyPref } = SB;
  SB.fw.set(fw.subarray(0, n));
  for (let i = 0; i < k; i++) {
    const len = clue[i];
    for (let s = 0; s + len <= n; s++) {
      let bw = 1;
      for (let p = s; p < s + len; p++) bw *= fw[p];
      bwT[i * MAXN + s] = bw;
    }
  }
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === 1 ? 1 : 0);
  const ew = (p) => 1 - fw[p];
  for (let i = 0; i <= k; i++) wB[i * MAXN + n] = i === k ? 1 : 0;
  for (let j = n - 1; j >= 0; j--) wB[k * MAXN + j] = cells[j] !== 2 ? wB[k * MAXN + j + 1] * ew(j) : 0;
  for (let i = k - 1; i >= 0; i--) {
    const len = clue[i];
    const row = i * MAXN, next = (i + 1) * MAXN;
    for (let j = n - 1; j >= 0; j--) {
      let v = cells[j] !== 2 ? wB[row + j + 1] * ew(j) : 0;
      const e = j + len;
      if (e <= n && emptyPref[e] - emptyPref[j] === 0) {
        const bw = bwT[row + j];
        if (bw > 0) {
          if (e === n) { if (i === k - 1) v += bw; }
          else if (cells[e] !== 2) v += bw * ew(e) * wB[next + e + 1];
        }
      }
      wB[row + j] = v;
    }
  }
  return wB[0]; // wB[0][0]: total weight of all completions of the row
}
// Sample one placement from the weighted distribution (exact sequential
// sampling: each block is drawn conditional on the previous ones, using the
// suffix weights in SB.wB). Returns an array of filled positions, or null.
function weightedSample(cells, n, clue, rng) {
  const k = clue.length;
  const { wB, bwT, emptyPref, fw } = SB;
  const ew = (p) => 1 - fw[p];
  const filled = [];
  let pos = 0;
  for (let i = 0; i < k; i++) {
    const len = clue[i];
    let rest = 0;
    for (let j = i + 1; j < k; j++) rest += clue[j] + 1;
    const starts = [];
    let tot = 0;
    let gapW = 1; // product of ew over the gap [pos, s)
    for (let s = pos; s + len + rest <= n; s++) {
      let wgt = 0;
      if (emptyPref[s + len] - emptyPref[s] === 0) {
        let bad = false;
        for (let p = pos; p < s; p++) if (cells[p] === 2) { bad = true; break; }
        if (!bad) {
          const bw = bwT[i * MAXN + s];
          if (bw > 0) {
            const e = s + len;
            if (e === n) { if (i === k - 1) wgt = gapW * bw; }
            else if (cells[e] !== 2) wgt = gapW * bw * ew(e) * wB[(i + 1) * MAXN + e + 1];
          }
        }
      }
      if (wgt > 0) { starts.push([s, wgt]); tot += wgt; }
      gapW *= ew(s); // cell s joins the gap for the next start
    }
    if (!starts.length) return null;
    let r = rng() * tot;
    let s = starts[starts.length - 1][0];
    for (const [st, wgt] of starts) { r -= wgt; if (r <= 0) { s = st; break; } }
    for (let p = s; p < s + len; p++) filled.push(p);
    pos = s + len + 1;
  }
  return filled;
}

// ---------- puzzle solver ----------
let LAST_NODES = 0;
let LAST_ATTEMPTS = 0;
function solvePuzzle(w, h, rowClues, colClues, nodeBudget, deadline, seedNums) {
  const g = new Int8Array(w * h); // 0 unknown, 1 empty, 2 filled
  const allRows = Array.from({ length: h }, (_, i) => i);
  const allCols = Array.from({ length: w }, (_, i) => i);
  const lineBuf = new Int8Array(MAXN);
  const getLine = (isRow, idx) => {
    const n = isRow ? w : h;
    if (isRow) for (let x = 0; x < w; x++) lineBuf[x] = g[idx * w + x];
    else for (let y = 0; y < h; y++) lineBuf[y] = g[y * w + idx];
    return n;
  };
  const applyLine = (isRow, idx, forced, n) => {
    let changed = false;
    if (isRow) {
      for (let x = 0; x < n; x++) {
        if (forced[x] !== 0 && g[idx * w + x] === 0) { g[idx * w + x] = forced[x]; changed = true; }
      }
    } else {
      for (let y = 0; y < n; y++) {
        if (forced[y] !== 0 && g[y * w + idx] === 0) { g[y * w + idx] = forced[y]; changed = true; }
      }
    }
    return changed;
  };
  // Propagate with a dirty queue. Returns false on contradiction.
  const propagate = (dirtyRows, dirtyCols) => {
    const rq = dirtyRows.slice(), cq = dirtyCols.slice();
    const inR = new Uint8Array(h), inC = new Uint8Array(w);
    for (const r of rq) inR[r] = 1;
    for (const c of cq) inC[c] = 1;
    while (rq.length || cq.length) {
      while (rq.length) {
        const y = rq.pop(); inR[y] = 0;
        const n = getLine(true, y);
        const forced = lineForced(lineBuf, n, rowClues[y]);
        if (forced === null) return false;
        const before = g.slice(y * w, y * w + w);
        if (!applyLine(true, y, forced, n)) continue;
        for (let x = 0; x < w; x++) if (before[x] === 0 && g[y * w + x] !== 0 && !inC[x]) { cq.push(x); inC[x] = 1; }
      }
      while (cq.length) {
        const x = cq.pop(); inC[x] = 0;
        const n = getLine(false, x);
        const forced = lineForced(lineBuf, n, colClues[x]);
        if (forced === null) return false;
        const before = new Int8Array(h);
        for (let y = 0; y < h; y++) before[y] = g[y * w + x];
        if (!applyLine(false, x, forced, n)) continue;
        for (let y = 0; y < h; y++) if (before[y] === 0 && g[y * w + x] !== 0 && !inR[y]) { rq.push(y); inR[y] = 1; }
      }
    }
    return true;
  };
  if (!propagate(allRows, allCols)) return g; // contradictory puzzle (should not happen)
  const base = g.slice(); // post-propagation state: every restart begins here
  let nodes = 0;
  // Search: branch on the most constrained line (fewest completions) that
  // still has unknown cells, row or column. Assign it a whole placement
  // drawn from the crossing-lines-marginal-weighted distribution, re-solve
  // the crossing lines, recurse. Placements are tried most likely first.
  const search = (rng) => {
    let best = null; // {isRow, idx, count}
    for (let y = 0; y < h; y++) {
      let unk = false;
      for (let x = 0; x < w; x++) if (g[y * w + x] === 0) { unk = true; break; }
      if (!unk) continue;
      const n = getLine(true, y);
      const c = buildCounts(lineBuf, n, rowClues[y]);
      if (c === 0) return false;
      if (!best || c < best.count) best = { isRow: true, idx: y, count: c };
    }
    for (let x = 0; x < w; x++) {
      let unk = false;
      for (let y = 0; y < h; y++) if (g[y * w + x] === 0) { unk = true; break; }
      if (!unk) continue;
      const n = getLine(false, x);
      const c = buildCounts(lineBuf, n, colClues[x]);
      if (c === 0) return false;
      if (!best || c < best.count) best = { isRow: false, idx: x, count: c };
    }
    if (!best) return true; // no unknowns: solved
    if (++nodes > nodeBudget) return false;
    if (Date.now() > deadline) return false;
    const { isRow, idx } = best;
    const n = getLine(isRow, idx);
    const cells = lineBuf.slice(0, n);
    const clue = isRow ? rowClues[idx] : colClues[idx];
    let placements;
    if (best.count <= 128) {
      // Few completions: try every one (exhaustive, no sampling gaps).
      placements = linePlacements(cells, n, clue, 128);
      if (placements.length === 0) return false;
    } else {
      // Many completions: sample from the marginal-weighted distribution.
      const marg = isRow ? rowMarginals(w, h, colClues, g, idx) : colMarginals(w, h, rowClues, g, idx);
      if (marg === null) return false; // a crossing line is impossible
      const fw = new Float64Array(n);
      for (let p = 0; p < n; p++) {
        let pr = marg[p];
        if (cells[p] === 0) pr = Math.min(0.99, Math.max(0.01, pr));
        fw[p] = pr;
      }
      const totalW = weightedTables(cells, n, clue, fw);
      if (totalW <= 0) return false; // line has no completion: contradiction
      const seen = new Set();
      placements = [];
      for (let i = 0; i < 80 && placements.length < 16; i++) {
        const pl = weightedSample(cells, n, clue, rng);
        if (pl === null) return false;
        const key = pl.join(',');
        if (seen.has(key)) continue;
        seen.add(key);
        placements.push(pl);
      }
      // Try the most likely placements first.
      const pw = (pl) => {
        const filled = new Set(pl);
        let wgt = 1;
        for (let p = 0; p < n; p++) wgt *= filled.has(p) ? fw[p] : 1 - fw[p];
        return wgt;
      };
      placements.sort((a, b) => pw(b) - pw(a));
    }
    const saved = g.slice();
    for (const pl of placements) {
      g.set(saved);
      const filled = new Set(pl);
      if (isRow) {
        for (let x = 0; x < w; x++) g[idx * w + x] = filled.has(x) ? 2 : 1;
        if (propagate([idx], allCols) && search(rng)) return true;
      } else {
        for (let y = 0; y < h; y++) g[y * w + idx] = filled.has(y) ? 2 : 1;
        if (propagate(allRows, [idx]) && search(rng)) return true;
      }
    }
    g.set(saved);
    return false;
  };
  const attempts = 6;
  const perAttempt = Math.max(50, Math.floor(nodeBudget / attempts));
  for (let a = 0; a < attempts; a++) {
    g.set(base);
    nodes = 0;
    nodeBudget = perAttempt;
    LAST_ATTEMPTS = a + 1;
    const rng = makeRng(hashSeed([...seedNums, a]));
    if (search(rng)) break;
    if (Date.now() > deadline) break;
  }
  LAST_NODES = nodes;
  return g;
}

// ---------- driver ----------
const ids = readdirSync(IN).sort();
for (let ii = 0; ii < ids.length; ii++) {
  const id = ids[ii];
  const text = readFileSync(IN + '/' + id + '/puzzle.txt', 'utf8');
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rowClues = lines.slice(1, 1 + h).map(clue);
  const colClues = lines.slice(1 + h, 1 + h + w).map(clue);
  const left = ids.length - ii;
  const share = Math.max(2000, Math.min(10000, ((DEADLINE - Date.now()) / left) * 2));
  const deadline = Math.min(DEADLINE, Date.now() + share);
  const size = w * h;
  const nodeBudget = process.env.MAKEFUN_NODEBUDGET ? +process.env.MAKEFUN_NODEBUDGET : (size < 1000 ? 2000 : size < 2500 ? 6000 : 12000);
  const seedNums = [w, h, ...rowClues.flat(), ...colClues.flat()];
  const t0 = Date.now();
  const g = solvePuzzle(w, h, rowClues, colClues, nodeBudget, deadline, seedNums);
  if (process.env.MAKEFUN_DEBUG) {
    let unk = 0; for (const c of g) if (c === 0) unk++;
    console.error(id, w + 'x' + h, 'nodes=' + LAST_NODES, 'attempts=' + LAST_ATTEMPTS, 'ms=' + (Date.now() - t0), 'unknown=' + unk);
  }
  const rows = [];
  for (let y = 0; y < h; y++) {
    let s = '';
    for (let x = 0; x < w; x++) s += g[y * w + x] === 2 ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(OUT + '/' + id, { recursive: true });
  writeFileSync(OUT + '/' + id + '/solution.txt', rows.join('\n') + '\n');
}
