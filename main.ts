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

// Fully deterministic: no wall-clock anywhere. Every phase is bounded by
// fixed work counters (probe trials, search nodes, BP sweeps, rounds), so
// the same input always produces the same output on any machine, fast or
// slow. (The old version cut phases off with Date.now() deadlines, so a
// slower machine took different search paths and produced different
// outputs — that is what failed the site's "Same result twice" check.)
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
  fW: new Float64Array(MAXN * MAXN),
  fw: new Float64Array(MAXN),
  prefP: new Float64Array(MAXN + 1),
  zeroP: new Int32Array(MAXN + 1),
  diff: new Float64Array(MAXN + 1),
};

// ---------- line solver ----------
// Returns SB.out (forced values: 0 unknown, 1 empty, 2 filled) or null on
// contradiction. cells is an Int8Array of length n; clue is number[].
function lineForced(cells, n, clue) {
  const k = clue.length;
  const { pref, suf, emptyPref, fillable, out } = SB;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === 1 ? 1 : 0);
  // (rangeEmpty(a,b) is inlined as emptyPref[b]-emptyPref[a]===0 below:
  // it was a closure called ~1200 times per line solve and dominated
  // the runtime; the arithmetic is identical.)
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
        if (s >= 0 && emptyPref[j] - emptyPref[s] === 0) {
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
        if (e <= n && emptyPref[e] - emptyPref[j] === 0) {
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
      if (emptyPref[s + len] - emptyPref[s] !== 0) continue;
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
  const { wB, bwT, emptyPref, prefP, zeroP } = SB;
  SB.fw.set(fw.subarray(0, n));
  // Block weights via prefix products (zeros counted separately, so a
  // zero fw inside the block gives weight 0 without a 0/0): the weight
  // of a block [s, s+len) is prefP[s+len]/prefP[s]. O(k*n) instead of
  // multiplying len factors per start. fw is clamped to >= 0.005 for
  // unknown cells, so the prefix products stay far from underflow.
  prefP[0] = 1; zeroP[0] = 0;
  for (let j = 0; j < n; j++) {
    if (fw[j] === 0) { prefP[j + 1] = prefP[j]; zeroP[j + 1] = zeroP[j] + 1; }
    else { prefP[j + 1] = prefP[j] * fw[j]; zeroP[j + 1] = zeroP[j]; }
  }
  for (let i = 0; i < k; i++) {
    const len = clue[i];
    for (let s = 0; s + len <= n; s++) {
      const e = s + len;
      bwT[i * MAXN + s] = zeroP[e] - zeroP[s] > 0 ? 0 : prefP[e] / prefP[s];
    }
  }
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === 1 ? 1 : 0);
  // (ew(p) = 1 - fw[p] is inlined below; it was a closure called once per
  // cell per table build, and the call overhead dominated these loops.)
  for (let i = 0; i <= k; i++) wB[i * MAXN + n] = i === k ? 1 : 0;
  for (let j = n - 1; j >= 0; j--) wB[k * MAXN + j] = cells[j] !== 2 ? wB[k * MAXN + j + 1] * (1 - fw[j]) : 0;
  for (let i = k - 1; i >= 0; i--) {
    const len = clue[i];
    const row = i * MAXN, next = (i + 1) * MAXN;
    for (let j = n - 1; j >= 0; j--) {
      let v = cells[j] !== 2 ? wB[row + j + 1] * (1 - fw[j]) : 0;
      const e = j + len;
      if (e <= n && emptyPref[e] - emptyPref[j] === 0) {
        const bw = bwT[row + j];
        if (bw > 0) {
          if (e === n) { if (i === k - 1) v += bw; }
          else if (cells[e] !== 2) v += bw * (1 - fw[e]) * wB[next + e + 1];
        }
      }
      wB[row + j] = v;
    }
  }
  return wB[0]; // wB[0][0]: total weight of all completions of the row
}
// Weighted line marginals: fw[p] is the incoming fill probability for cell
// p (from the other orientation; 0/1 for known cells). Fills out[p] with
// P(cell p filled) under the line's completion distribution weighted by fw,
// and returns the total weight (0 when the line is impossible). The
// marginal's numerator for a filled cell includes that cell's own weight
// fw[p]; a belief-propagation factor message to the cell must exclude it,
// which the caller does by dividing the filled/empty parts by fw[p] /
// 1-fw[p] (the cavity correction).
function weightedMarginals(cells, n, clue, fw, out) {
  const k = clue.length;
  const total = weightedTables(cells, n, clue, fw);
  if (total <= 0) return 0;
  const { fW, wB, bwT, emptyPref, diff } = SB;
  // (ew(p) = 1 - fw[p] is inlined below; it was a closure called once per
  // cell per table build, and the call overhead dominated these loops.)
  // Forward table fW[i][j]: weight of placing blocks 0..i-1 in [0,j) with
  // cell j-1 empty (mirror of lineForced's pref, weighted).
  fW[0] = 1;
  for (let j = 1; j <= n; j++) fW[j] = cells[j - 1] !== 2 ? fW[j - 1] * (1 - fw[j - 1]) : 0;
  for (let i = 1; i <= k; i++) {
    const len = clue[i - 1];
    const row = i * MAXN, prev = (i - 1) * MAXN;
    fW[row] = 0;
    for (let j = 1; j <= n; j++) {
      let v = cells[j - 1] !== 2 ? fW[row + j - 1] * (1 - fw[j - 1]) : 0;
      const s = j - len;
      if (s >= 0 && emptyPref[j] - emptyPref[s] === 0) {
        if (s === 0) { if (i === 1) v += bwT[prev]; }
        else if (cells[s - 1] !== 2) v += fW[prev + s - 1] * (1 - fw[s - 1]) * bwT[prev + s];
      }
      fW[row + j] = v;
    }
  }
  // Filled marginals via a difference array: a placement of block i at
  // start s contributes the same weight C to every cell it covers, so
  // add C at s and subtract it at s+len, then prefix-sum once. This
  // computes exactly the old per-cell sum (same terms, added in a
  // different order) in O(k*n) instead of O(n*k*len).
  for (let p = 0; p <= n; p++) diff[p] = 0;
  for (let i = 0; i < k; i++) {
    const len = clue[i];
    const fRow = i * MAXN, bRow = (i + 1) * MAXN;
    for (let s = 0; s + len <= n; s++) {
      if (emptyPref[s + len] - emptyPref[s] !== 0) continue;
      const pre = s === 0 ? (i === 0 ? 1 : 0) : (cells[s - 1] !== 2 ? fW[fRow + s - 1] * (1 - fw[s - 1]) : 0);
      if (!pre) continue;
      const e = s + len;
      let suf;
      if (e === n) suf = i === k - 1 ? 1 : 0;
      else suf = cells[e] !== 2 ? (1 - fw[e]) * wB[bRow + e + 1] : 0;
      if (!suf) continue;
      const c = pre * bwT[i * MAXN + s] * suf;
      diff[s] += c; diff[e] -= c;
    }
  }
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    if (cells[p] === 2) { out[p] = 1; continue; }
    if (cells[p] === 1) { out[p] = 0; continue; }
    out[p] = run / total;
  }
  return total;
}

// Sample one placement from the weighted distribution (exact sequential
// sampling: each block is drawn conditional on the previous ones, using the
// suffix weights in SB.wB). Returns an array of filled positions, or null.
function weightedSample(cells, n, clue, rng) {
  const k = clue.length;
  const { wB, bwT, emptyPref, fw } = SB;
  // (ew(p) = 1 - fw[p] is inlined below; it was a closure in this loop.)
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
            else if (cells[e] !== 2) wgt = gapW * bw * (1 - fw[e]) * wB[(i + 1) * MAXN + e + 1];
          }
        }
      }
      if (wgt > 0) { starts.push([s, wgt]); tot += wgt; }
      gapW *= 1 - fw[s]; // cell s joins the gap for the next start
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
let LAST_CNODES = 0;
let LAST_ATTEMPTS = 0;
let LAST_UNK_DEC = -1;
let LAST_DC_ROUNDS = 0;
let LAST_ROOT_COUNT = 0;
function solvePuzzle(w, h, rowClues, colClues, nodeBudget, seedNums) {
  LAST_UNK_DEC = -1;
  LAST_DC_ROUNDS = 0;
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
        // lineBuf still holds this line's pre-apply values (lineForced
        // never writes its input), so newly determined cells are those
        // that were 0 in lineBuf and are set in g now. No snapshot copy.
        if (!applyLine(true, y, forced, n)) continue;
        for (let x = 0; x < w; x++) if (lineBuf[x] === 0 && g[y * w + x] !== 0 && !inC[x]) { cq.push(x); inC[x] = 1; }
      }
      while (cq.length) {
        const x = cq.pop(); inC[x] = 0;
        const n = getLine(false, x);
        const forced = lineForced(lineBuf, n, colClues[x]);
        if (forced === null) return false;
        // lineBuf still holds this line's pre-apply values (see above).
        if (!applyLine(false, x, forced, n)) continue;
        for (let y = 0; y < h; y++) if (lineBuf[y] === 0 && g[y * w + x] !== 0 && !inR[y]) { rq.push(y); inR[y] = 1; }
      }
    }
    return true;
  };
  if (!propagate(allRows, allCols)) return g; // contradictory puzzle (should not happen)
  // Single-cell probing: for each unknown cell, try both values with
  // propagation; if one contradicts, the other is forced. Repeat to a
  // fixed point. Measured on the practice set: i005 collapses from 1874
  // unknowns to 26 in ~1s, i006 from 1851 to 25 in ~0.1s; the 60-70
  // puzzles barely move (0-84 forced), so probing alone is not enough
  // there and the search below still has to do the work.
  {
    let changed = true;
    // Deterministic work cap: at most PROBE_TRIAL_CAP unknown cells
    // examined (each tried at both values with propagation). Replaces
    // the old wall-clock cutoff, which made the result load-dependent.
    let probeTrials = 0;
    const PROBE_TRIAL_CAP = 6000;
    for (let round = 0; round < 12 && changed && probeTrials < PROBE_TRIAL_CAP; round++) {
      changed = false;
      for (let y = 0; y < h && probeTrials < PROBE_TRIAL_CAP; y++) {
        for (let x = 0; x < w; x++) {
          if (g[y * w + x] !== 0) continue;
          probeTrials++;
          const snap = g.slice();
          g[y * w + x] = 2;
          if (!propagate([y], [x])) {
            g.set(snap);
            g[y * w + x] = 1;
            if (!propagate([y], [x])) return g;
            changed = true;
            continue;
          }
          g.set(snap);
          g[y * w + x] = 1;
          if (!propagate([y], [x])) {
            g.set(snap);
            g[y * w + x] = 2;
            if (!propagate([y], [x])) return g;
            changed = true;
            continue;
          }
          g.set(snap);
        }
      }
    }
  }
  let base = g.slice(); // post-propagation-and-probing state: every restart begins here
  let nodes = 0;
  let searchUseBP = false; // later attempts sample from BP messages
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
    if (nodes === 0) LAST_ROOT_COUNT = best.count;
    if (++nodes > nodeBudget) return false;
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
      // Many completions: sample from a weighted distribution. Attempt 0
      // uses the exact uniform marginals of the crossing lines (the path
      // that solves the medium instances); later attempts use the BP
      // factor messages, which carry global information the uniform
      // marginals lack. Known cells get 0/1 weights; unknown cells are
      // clamped so no placement is ever fully ruled out by a message.
      const fw = new Float64Array(n);
      if (searchUseBP && bpReady) {
        for (let p = 0; p < n; p++) {
          if (cells[p] === 2) { fw[p] = 1; continue; }
          if (cells[p] === 1) { fw[p] = 0; continue; }
          const m = isRow ? colM[idx * w + p] : rowM[p * w + idx];
          fw[p] = Math.min(0.99, Math.max(0.01, m));
        }
      } else {
        const marg = isRow ? rowMarginals(w, h, colClues, g, idx) : colMarginals(w, h, rowClues, g, idx);
        if (marg === null) return false; // a crossing line is impossible
        for (let p = 0; p < n; p++) {
          let pr = marg[p];
          if (cells[p] === 0) pr = Math.min(0.99, Math.max(0.01, pr));
          fw[p] = pr;
        }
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
  // Cell-branching DFS (phase 2): assign ONE cell at a time and propagate.
  // A node here costs only an incremental propagate (~0.1ms) versus ~30ms
  // for a whole-line placement node, so it can explore orders of magnitude
  // more nodes. Branching cell: the most confident unknown cell (marginal
  // farthest from 0.5) of the line with the fewest unknowns; values tried
  // in marginal order. Only the changed cell's row and column are dirtied.
  let cNodes = 0;
  const cellSearch = (budget) => {
    let bestLine = null; // {isRow, idx, unk}
    for (let y = 0; y < h; y++) {
      let unk = 0;
      for (let x = 0; x < w; x++) if (g[y * w + x] === 0) unk++;
      if (unk > 0 && (!bestLine || unk < bestLine.unk)) bestLine = { isRow: true, idx: y, unk };
    }
    for (let x = 0; x < w; x++) {
      let unk = 0;
      for (let y = 0; y < h; y++) if (g[y * w + x] === 0) unk++;
      if (unk > 0 && (!bestLine || unk < bestLine.unk)) bestLine = { isRow: false, idx: x, unk };
    }
    if (!bestLine) return true; // no unknowns: solved
    if (++cNodes > budget) return false;
    const { isRow, idx } = bestLine;
    const n = getLine(isRow, idx);
    const cells = lineBuf.slice(0, n);
    const clue = isRow ? rowClues[idx] : colClues[idx];
    const total = buildCounts(cells, n, clue);
    if (total === 0) return false;
    const { cntF, cntB, emptyPref } = SB;
    const k = clue.length;
    let bi = -1, bestConf = -1, biMarg = 0.5;
    for (let p = 0; p < n; p++) {
      if (cells[p] !== 0) continue;
      let sum = 0;
      for (let i = 0; i < k; i++) {
        const len = clue[i];
        const sLo = Math.max(0, p - len + 1), sHi = Math.min(p, n - len);
        for (let s = sLo; s <= sHi; s++) {
          if (emptyPref[s + len] - emptyPref[s] !== 0) continue;
          const pre = s === 0 ? (i === 0 ? 1 : 0) : (cells[s - 1] !== 2 ? cntF[i * MAXN + s - 1] : 0);
          if (!pre) continue;
          const e = s + len;
          const suf = e === n ? (i === k - 1 ? 1 : 0) : (cells[e] !== 2 ? cntB[(i + 1) * MAXN + e + 1] : 0);
          sum += pre * suf;
        }
      }
      const marg = sum / total;
      const conf = Math.abs(marg - 0.5);
      if (conf > bestConf) { bestConf = conf; bi = p; biMarg = marg; }
    }
    if (bi < 0) return false;
    const first = biMarg >= 0.5 ? 2 : 1;
    const saved = g.slice();
    for (const v of [first, 3 - first]) {
      g.set(saved);
      if (isRow) {
        g[idx * w + bi] = v;
        if (propagate([idx], [bi]) && cellSearch(budget)) return true;
      } else {
        g[bi * w + idx] = v;
        if (propagate([bi], [idx]) && cellSearch(budget)) return true;
      }
    }
    g.set(saved);
    return false;
  };
  // ---------- stage 3: belief propagation + decimation ----------
  // Each cell belongs to exactly one row factor and one column factor, so
  // the message a row factor sends to a cell is that cell's marginal
  // under the row's completions weighted by the column factors' messages
  // (and vice versa). The cavity correction divides the filled/empty
  // parts by the cell's own incoming weight, so a factor never echoes
  // the cell's own message back to it (that bug over-polarizes beliefs).
  // Messages are damped (0.5) and clamped; the combined belief is the
  // normalized product of the two factor messages. Decimation fixes the
  // most confident cells in small batches, propagates, and shrinks the
  // batch on contradiction; a single contradicting cell is flipped (its
  // believed value is proven impossible, so the other is forced).
  const rowM = new Float64Array(w * h);
  const colM = new Float64Array(w * h);
  const dcBatchMax = 64;
  const dcBatch0 = 32;
  const dcSweeps = 24;
  const dcRounds = 120;
  const dcConf = 0.25;
  // Deterministic work cap for all of decimation (shared across the
  // backtrack-restart recursion below): at most this many BP sweeps in
  // total. Replaces the old wall-clock deadline for the phase. It also
  // bounds the phase's worst-case wall time: a sweep is ~4ms, so 900
  // sweeps is ~4s worst case for one instance, and typical use is
  // 130-450. (A pathological set once burned 350s total, almost all
  // of it in the unbounded cell search below, so every phase here
  // carries a fixed work cap, never a clock.)
  const DC_SWEEP_CAP = 900;
  let dcSweepsUsed = 0;
  const bpSweep = () => {
    let maxCh = 0;
    const fw = new Float64Array(MAXN);
    const mg = new Float64Array(MAXN);
    for (let y = 0; y < h; y++) {
      const n = getLine(true, y);
      const cells = lineBuf; // no slice: weightedMarginals only reads cells[0..n)
      for (let x = 0; x < n; x++) {
        const c = colM[y * w + x];
        fw[x] = cells[x] === 2 ? 1 : cells[x] === 1 ? 0 : Math.min(0.995, Math.max(0.005, c));
      }
      if (weightedMarginals(cells, n, rowClues[y], fw, mg) <= 0) return -1;
      for (let x = 0; x < n; x++) {
        if (cells[x] !== 0) continue;
        const f = fw[x];
        const m = mg[x];
        const fc = m / f;
        const ec = (1 - m) / (1 - f);
        const nm = Math.min(0.999, Math.max(0.001, fc / (fc + ec)));
        const idx = y * w + x;
        const nv = rowM[idx] + 0.5 * (nm - rowM[idx]);
        const ch = Math.abs(nv - rowM[idx]);
        if (ch > maxCh) maxCh = ch;
        rowM[idx] = nv;
      }
    }
    for (let x = 0; x < w; x++) {
      const n = getLine(false, x);
      const cells = lineBuf; // no slice: weightedMarginals only reads cells[0..n)
      for (let y = 0; y < n; y++) {
        const r = rowM[y * w + x];
        fw[y] = cells[y] === 2 ? 1 : cells[y] === 1 ? 0 : Math.min(0.995, Math.max(0.005, r));
      }
      if (weightedMarginals(cells, n, colClues[x], fw, mg) <= 0) return -1;
      for (let y = 0; y < n; y++) {
        if (cells[y] !== 0) continue;
        const f = fw[y];
        const m = mg[y];
        const fc = m / f;
        const ec = (1 - m) / (1 - f);
        const nm = Math.min(0.999, Math.max(0.001, fc / (fc + ec)));
        const idx = y * w + x;
        const nv = colM[idx] + 0.5 * (nm - colM[idx]);
        const ch = Math.abs(nv - colM[idx]);
        if (ch > maxCh) maxCh = ch;
        colM[idx] = nv;
      }
    }
    return maxCh;
  };
  // Root check: find the most constrained line; if it has few
  // completions, try every one with propagation. If all contradict, the
  // current grid is proven unsolvable (any solution must use one of
  // those completions). Returns true when the grid may be solvable,
  // false when proven unsolvable. With many completions it cannot
  // prove anything and returns true.
  const verifyRoot = () => {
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
    if (!best) return true; // solved
    const { isRow, idx, count } = best;
    if (count > 128) return true; // cannot prove: sampling is inconclusive
    const n = getLine(isRow, idx);
    const cells = lineBuf.slice(0, n);
    const clue = isRow ? rowClues[idx] : colClues[idx];
    const placements = linePlacements(cells, n, clue, 128);
    const saved = g.slice();
    for (const pl of placements) {
      g.set(saved);
      const filled = new Set(pl);
      let ok;
      if (isRow) {
        for (let x = 0; x < w; x++) g[idx * w + x] = filled.has(x) ? 2 : 1;
        ok = propagate([idx], allCols);
      } else {
        for (let y = 0; y < h; y++) g[y * w + idx] = filled.has(y) ? 2 : 1;
        ok = propagate(allRows, [idx]);
      }
      if (ok) { g.set(saved); return true; }
    }
    g.set(saved);
    return false;
  };
  const decimate = (btUsed = 0) => {
    // Warm-start from the precomputed BP messages when available (same
    // grid); otherwise start at 0.5. Known cells are always 0/1.
    const resetMessages = () => {
      for (let i = 0; i < w * h; i++) {
        if (g[i] === 2) { rowM[i] = 1; colM[i] = 1; }
        else if (g[i] === 1) { rowM[i] = 0; colM[i] = 0; }
        else { rowM[i] = 0.5; colM[i] = 0.5; }
      }
    };
    for (let i = 0; i < w * h; i++) {
      if (g[i] === 2) { rowM[i] = 1; colM[i] = 1; }
      else if (g[i] === 1) { rowM[i] = 0; colM[i] = 0; }
      else if (!bpReady) { rowM[i] = 0.5; colM[i] = 0.5; }
    }
    let batch = dcBatch0;
    let batchCap = dcBatchMax;
    let rounds = 0;
    let backtracks = btUsed;
    const hist = []; // grid snapshot after each kept round; hist.length === rounds
    // The current grid is proven unsolvable (a flip contradiction proves
    // it: one cell contradicts at both values). Revert a few rounds and
    // continue carefully; returns false when no backtrack is left.
    const tryBacktrack = () => {
      if (backtracks >= 3 || hist.length < 4) return false;
      backtracks++;
      g.set(hist[hist.length - 4]);
      hist.length -= 3;
      rounds = hist.length;
      LAST_DC_ROUNDS = rounds;
      batch = 1;
      batchCap = 16;
      resetMessages();
      if (process.env.MAKEFUN_DEBUG) console.error('DC backtrack #' + backtracks + ' to round ' + rounds);
      return true;
    };
    // Probe the current grid with a short line search. Returns 'solved',
    // 'poison' (proven unsolvable: the root line's placements were
    // exhaustive and all failed, without hitting the node budget),
    // or 'unknown' (inconclusive). The node budget is deliberately
    // small: this probe is only insurance against a poisoned grid
    // (it never fires on the practice set), and each node costs a
    // full line scan plus up to 16 placement propagations, so a
    // 60-node probe was the single biggest cost in decimation.
    const probePoison = () => {
      const nb = nodeBudget, ub = searchUseBP, nd = nodes;
      searchUseBP = false;
      nodes = 0;
      nodeBudget = 24;
      const rng = makeRng(hashSeed([...seedNums, 999]));
      const ok = search(rng);
      const used = nodes;
      nodeBudget = nb; searchUseBP = ub; nodes = nd;
      if (ok) return 'solved';
      // Deterministic poison test: the probe exhausted all placements
      // within its fixed 24-node budget (used < 24 means it stopped
      // because there was nothing left to try, not because of a
      // cutoff). No wall-clock is involved.
      if (LAST_ROOT_COUNT <= 128 && used < 24) return 'poison';
      return 'unknown';
    };
    while (rounds < dcRounds && dcSweepsUsed < DC_SWEEP_CAP) {
      let ch = 1;
      let sweeps = 0;
      for (let s = 0; s < dcSweeps && ch > 1e-3; s++) {
        ch = bpSweep();
        dcSweepsUsed++;
        sweeps = s + 1;
        if (ch < 0) {
          if (!tryBacktrack()) {
            if (process.env.MAKEFUN_DEBUG) console.error('DC abort: BP contradiction at round ' + rounds);
            return false;
          }
          break;
        }
      }
      if (ch < 0) continue; // backtracked: restart the round from the reverted grid
      if (process.env.MAKEFUN_DEBUG && rounds === 0) {
        const bs = [];
        for (let i = 0; i < w * h; i++) {
          if (g[i] !== 0) continue;
          const rm = rowM[i], cm = colM[i];
          bs.push(rm * cm / (rm * cm + (1 - rm) * (1 - cm)));
        }
        bs.sort((a, b) => Math.abs(b - 0.5) - Math.abs(a - 0.5));
        console.error('BP round0: sweeps=' + sweeps + ' finalCh=' + ch.toFixed(5) +
          ' topBeliefs=' + bs.slice(0, 8).map(b => b.toFixed(3)).join(',') +
          ' n>0.9=' + bs.filter(b => b > 0.9 || b < 0.1).length +
          ' n>0.75=' + bs.filter(b => b > 0.75 || b < 0.25).length);
      }
      const cand = [];
      for (let i = 0; i < w * h; i++) {
        if (g[i] !== 0) continue;
        const rm = rowM[i], cm = colM[i];
        const b = rm * cm / (rm * cm + (1 - rm) * (1 - cm));
        cand.push([Math.abs(b - 0.5), i, b >= 0.5 ? 2 : 1]);
      }
      if (!cand.length) return true;
      cand.sort((a, b) => b[0] - a[0]);
      if (cand[0][0] < dcConf) {
        if (process.env.MAKEFUN_DEBUG) {
          const vr = verifyRoot();
          let minC = Infinity;
          for (let y = 0; y < h; y++) {
            const n = getLine(true, y);
            const c = buildCounts(lineBuf, n, rowClues[y]);
            if (c > 0 && c < minC) minC = c;
          }
          for (let x = 0; x < w; x++) {
            const n = getLine(false, x);
            const c = buildCounts(lineBuf, n, colClues[x]);
            if (c > 0 && c < minC) minC = c;
          }
          console.error('DC stall: rounds=' + rounds + ' minCount=' + minC + ' verifyRoot=' + vr);
        }
        break; // stall: probe the final state below before giving up
      }
      const take = cand.slice(0, batch);
      const snap = g.slice();
      const dR = [], dC = [];
      const seenR = new Uint8Array(h), seenC = new Uint8Array(w);
      for (const [, i] of take) {
        const y = (i / w) | 0, x = i % w;
        if (!seenR[y]) { seenR[y] = 1; dR.push(y); }
        if (!seenC[x]) { seenC[x] = 1; dC.push(x); }
      }
      for (const [, i, v] of take) g[i] = v;
      // A batch that propagates but leaves the grid proven unsolvable
      // (verifyRoot) poisoned it: revert the whole batch, halve, retry.
      if (propagate(dR, dC) && verifyRoot()) {
        for (let i = 0; i < w * h; i++) {
          if (g[i] === 2) { rowM[i] = 1; colM[i] = 1; }
          else if (g[i] === 1) { rowM[i] = 0; colM[i] = 0; }
        }
        if (batch < batchCap) batch = Math.min(batchCap, batch * 2);
        hist.push(g.slice());
        rounds++;
        LAST_DC_ROUNDS = rounds;
        let unk = 0;
        for (const c of g) if (c === 0) unk++;
        if (process.env.MAKEFUN_DEBUG && rounds % 5 === 0) console.error('  DC round ' + rounds + ' batch=' + batch + ' unk=' + unk);
        if (unk === 0) return true;
        // Periodic poison probe: catch a poisoned grid while there is
        // still time to backtrack and resume, not only at the end.
        // Every 10 rounds is enough: the probe is expensive and it
        // never fires on the practice set; the exit probe stays.
        if (rounds % 10 === 0) {
          const pr = probePoison();
          if (pr === 'solved') return true;
          if (pr === 'poison') {
            if (!tryBacktrack()) {
              if (process.env.MAKEFUN_DEBUG) console.error('DC abort: probe poison at round ' + rounds);
              return false;
            }
            if (process.env.MAKEFUN_DEBUG) console.error('DC probe-poison at round ' + rounds + ': backtracked');
          }
        }
        continue;
      }
      g.set(snap);
      if (batch > 1) { batch = Math.max(1, batch >> 1); continue; }
      // Single cell contradicted or proven impossible: its believed
      // value is impossible, so the other is forced. Flip it.
      const ci = take[0][1];
      g[ci] = 3 - take[0][2];
      if (!propagate([(ci / w) | 0], [ci % w])) {
        // Both values contradict: the grid was already poisoned.
        // Backtrack a few rounds instead of aborting decimation.
        if (!tryBacktrack()) {
          if (process.env.MAKEFUN_DEBUG) console.error('DC abort: flip contradiction at round ' + rounds);
          g.set(snap); return false;
        }
        continue;
      }
      rowM[ci] = g[ci] === 2 ? 1 : 0;
      colM[ci] = rowM[ci];
      hist.push(g.slice());
      rounds++;
      LAST_DC_ROUNDS = rounds;
    }
    if (process.env.MAKEFUN_DEBUG) {
      let unk = 0;
      for (const c of g) if (c === 0) unk++;
      console.error('DC exit: rounds=' + rounds + ' unk=' + unk + ' sweepsUsed=' + dcSweepsUsed);
    }
    // Probe the final state: a proven-poison result means an earlier
    // round poisoned it; backtrack and resume decimation from there.
    const pres = probePoison();
    if (pres === 'solved') return true;
    if (pres === 'poison' && tryBacktrack()) {
      if (process.env.MAKEFUN_DEBUG) console.error('DC probe-poison: resuming decimation');
      return decimate(backtracks);
    }
    return false;
  };
  // Precompute BP messages on the current grid (post-probing). The line
  // search's later attempts sample placements weighted by them instead
  // of by uniform crossing marginals; decimation warm-starts from them.
  let bpReady = false;
  const computeBP = () => {
    for (let i = 0; i < w * h; i++) {
      if (g[i] === 2) { rowM[i] = 1; colM[i] = 1; }
      else if (g[i] === 1) { rowM[i] = 0; colM[i] = 0; }
      else { rowM[i] = 0.5; colM[i] = 0.5; }
    }
    let ch = 1;
    for (let s = 0; s < dcSweeps && ch > 1e-3; s++) {
      ch = bpSweep();
      if (ch < 0) { bpReady = false; return; }
    }
    bpReady = true;
  };
  const attempts = 6;
  const perAttempt = Math.max(50, Math.floor(nodeBudget / attempts));
  // Phase 1 (line placements): a fixed number of attempts, each capped
  // by a fixed node budget. No wall-clock: the same input always runs
  // the same attempts. The line search solves the small and medium
  // instances in a few nodes, so it needs little budget there.
  let solved = false;
  // Phase 1 (line search) is skipped when probing leaves a huge grid:
  // it never solves those, and decimation needs the time. Medium
  // instances (few unknowns after probing) still go through it.
  let unkAfterProbe = 0;
  for (const c of g) if (c === 0) unkAfterProbe++;
  if (unkAfterProbe <= 1000) {
    for (let a = 0; a < attempts; a++) {
      g.set(base);
      nodes = 0;
      nodeBudget = perAttempt;
      LAST_ATTEMPTS = a + 1;
      searchUseBP = a >= 1;
      // BP messages are only needed from attempt 1 on; computing them
      // lazily keeps the fast attempt-0 path (which solves the medium
      // instances) free of the BP cost.
      if (searchUseBP && !bpReady) {
        let unk = 0;
        for (const c of g) if (c === 0) unk++;
        if (unk > 0) computeBP();
      }
      const rng = makeRng(hashSeed([...seedNums, a]));
      if (search(rng)) { solved = true; break; }
    }
  }
  // Endgame from the current base: line search first (on a reduced grid
  // the most-constrained lines have few completions, so exhaustive
  // placement tries are strong), then cell DFS. All budgets are fixed
  // node counts, never wall-clock. Both budgets are deliberately
  // small: the line search either solves a reduced grid in a few
  // nodes or burns its budget on a hard one (each node tries up to
  // 16 placements, each with a full propagation, so 1,000 nodes once
  // cost ~15s on one instance — the timeout this solver was
  // rejected for), and the cell search has never solved anything in
  // testing: on a poisoned grid it cannot succeed at any budget, and
  // 100,000 nodes once burned ~100s on a single instance. 120 / 800
  // nodes are ~1-2s worst case each and keep the mop-up they are for.
  const endgame = () => {
    searchUseBP = false;
    for (let a = 0; a < 2; a++) {
      g.set(base);
      nodes = 0;
      nodeBudget = 120;
      const rng = makeRng(hashSeed([...seedNums, 200 + a]));
      if (search(rng)) return true;
    }
    g.set(base);
    cNodes = 0;
    return cellSearch(800);
  };
  if (!solved) {
    // Stage 3: BP + decimation, bounded by the fixed sweep cap; the
    // endgame below gets its own fixed node budgets. Decimation only
    // runs on puzzles the line search already failed, so a
    // wrong-but-consistent batch can only cost a puzzle that was
    // scoring 0 anyway.
    const preDec = base.slice();
    if (decimate()) solved = true;
    else {
      let unkDec = 0, unkBase = 0;
      for (const c of g) if (c === 0) unkDec++;
      for (const c of base) if (c === 0) unkBase++;
      LAST_UNK_DEC = unkDec;
      let usedDec = false;
      if (unkDec < unkBase) { base = g.slice(); usedDec = true; }
      if (unkDec > 0) {
        if (endgame()) solved = true;
        else if (usedDec && unkBase <= 500) {
          // Decimation may have poisoned the grid: retry the endgame
          // from the pre-decimation base. Only when that base is
          // already fairly reduced: from thousands of unknowns the
          // line search and the 800-node cell search cannot solve
          // it, and the retry just burns the whole endgame budget
          // a second time (on the two unsolved fresh-set instances
          // the base has ~4,000 unknowns, so this skips a pure
          // failure cost; on every solved instance the first
          // endgame call already succeeds, so this never fires).
          base = preDec;
          if (endgame()) solved = true;
        }
      }
    }
  }
  LAST_NODES = nodes;
  LAST_CNODES = cNodes;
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
  const size = w * h;
  const nodeBudget = process.env.MAKEFUN_NODEBUDGET ? +process.env.MAKEFUN_NODEBUDGET : (size < 1000 ? 2000 : size < 2500 ? 6000 : 12000);
  const seedNums = [w, h, ...rowClues.flat(), ...colClues.flat()];
  const g = solvePuzzle(w, h, rowClues, colClues, nodeBudget, seedNums);
  if (process.env.MAKEFUN_DEBUG) {
    let unk = 0; for (const c of g) if (c === 0) unk++;
    console.error(id, w + 'x' + h, 'nodes=' + LAST_NODES, 'cnodes=' + LAST_CNODES, 'attempts=' + LAST_ATTEMPTS, 'unkDec=' + LAST_UNK_DEC, 'dcrounds=' + LAST_DC_ROUNDS, 'unknown=' + unk);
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
