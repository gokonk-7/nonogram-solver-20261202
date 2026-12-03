// Nonogram solver — my own implementation.
//
// Strategy, in order of strength:
//   1. Exact line solving (forward/backward DP over block placements) to a fixed point.
//   2. Cell probing on small/medium puzzles (try each unknown cell both ways; a value
//      that contradicts is ruled out, common consequences are kept).
//   3. Belief propagation: per-line marginals from a forward-backward DP over placements,
//      combined across rows and columns and iterated to a fixed point, then decimation
//      (fix the cells BP is sure about, re-propagate, repeat).
//   4. Depth-first search over the small residual, branching on the cell BP is most
//      sure about, likeliest value first, with propagation at every node.
//
// Determinism: every budget is counted in units of work (line solves, BP iterations),
// never in wall-clock time, so two executions write the same bytes. No randomness,
// no clock reads, no environment reads beyond the two input/output directories.
//
// Usage (as the grader runs it): node main.ts
//   MAKEFUN_INPUT_DIR  (default /input)  holds i001..i010/puzzle.txt
//   MAKEFUN_OUTPUT_DIR (default /output) receives i001..i010/solution.txt
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + H).map(clue);
  const cols = lines.slice(1 + H, 1 + H + W).map(clue);
  return { W, H, rows, cols };
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(puzzle, grid) {
  const { W, H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const line = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    if (!same(lineClue(line.subarray(0, W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    if (!same(lineClue(line.subarray(0, H)), cols[x])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Solver: one puzzle, with a deterministic work budget.
// ---------------------------------------------------------------------------

class Solver {
  constructor(puzzle, budget) {
    this.p = puzzle;
    this.W = puzzle.W;
    this.H = puzzle.H;
    this.budget = budget;
    this.work = 0; // line solves spent
    this.maxL = Math.max(this.W, this.H);
    this.maxK = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) this.maxK = Math.max(this.maxK, c.length);
    // Scratch, reused by every line solve (single-threaded, no reentrancy).
    const S = (this.maxK + 1) * (this.maxL + 2);
    this.fwd = new Uint8Array(S);
    this.bwd = new Uint8Array(S);
    this.fwdF = new Float64Array(S); // float DP for BP marginals
    this.bwdF = new Float64Array(S);
    this.diff = new Float64Array(this.maxL + 1);
    this.pp = new Float64Array(this.maxL + 1); // prefix products of priors (BP)
    this.canEmpty = new Uint8Array(this.maxL);
    this.fillMark = new Int32Array(this.maxL + 1);
    this.emptyBefore = new Int32Array(this.maxL + 1);
    this.filledBefore = new Int32Array(this.maxL + 1);
    this.lineBuf = new Int8Array(this.maxL);
    this.lineOut = new Int8Array(this.maxL);
    this.prior = new Float64Array(this.maxL);
    this.marg = new Float64Array(this.maxL);
    // Dirty-line queues. Each cell is decided at most once per propagate call,
    // so total enqueues stay under (W + H) + N; size generously above that.
    const qcap = 2 * this.W * this.H + this.W + this.H + 16;
    this.rowQ = new Int32Array(qcap);
    this.colQ = new Int32Array(qcap);
    this.rowInQ = new Uint8Array(this.H);
    this.colInQ = new Uint8Array(this.W);
  }

  // One line solved exactly: `line` (length L, values 0/1/2) against `clue`.
  // Writes the cells every consistent placement agrees on into `out` (0/1/2).
  // Returns false when no placement fits (contradiction).
  solveLine(line, clue, out) {
    const L = line.length;
    const k = clue.length;
    const { emptyBefore: eb, filledBefore: fb, fwd, bwd } = this;
    for (let i = 0; i < L; i++) {
      eb[i + 1] = eb[i] + (line[i] === EMPTY ? 1 : 0);
      fb[i + 1] = fb[i] + (line[i] === FILLED ? 1 : 0);
    }
    const W1 = L + 1;
    const W2 = L + 2;
    // Scratch is reused across calls: the DP never writes fwd[j][0] (j>=1) or
    // bwd[j][L] (j<k), but reads them, so zero them explicitly (a stale 1 there
    // admits phantom placements and the solver settles almost nothing).
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
    // fwd[j*(L+1)+i]: blocks 0..j-1 fit in [0,i).
    for (let i = 0; i <= L; i++) fwd[i] = fb[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && eb[i] - eb[s] === 0) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    // bwd[j*(L+2)+i]: blocks j..k-1 fit in [i,L).
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = fb[L] - fb[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && eb[e] - eb[i] === 0) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    // canEmpty[c]: some placement leaves c empty; fillMark: placements covering c.
    const canEmpty = this.canEmpty;
    canEmpty.fill(0, 0, L);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    const fillMark = this.fillMark;
    fillMark.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (eb[s + len] - eb[s] !== 0) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  // Line solving to a fixed point on `grid` (changed in place).
  // dirtyRows/dirtyCols (Uint8Array, 1 = solve this line) seed the queues; null = all.
  // Returns 'solved' | 'stuck' | 'contradiction'. 'stuck' also covers budget exhaustion.
  propagate(grid, dirtyRows = null, dirtyCols = null) {
    const { W, H, p } = this;
    const { rowQ, colQ, rowInQ, colInQ, lineBuf, lineOut } = this;
    let rh = 0, rt = 0, ch = 0, ct = 0;
    rowInQ.fill(0);
    colInQ.fill(0);
    for (let y = 0; y < H; y++) {
      if (!dirtyRows || dirtyRows[y]) {
        rowQ[rt++] = y;
        rowInQ[y] = 1;
      }
    }
    for (let x = 0; x < W; x++) {
      if (!dirtyCols || dirtyCols[x]) {
        colQ[ct++] = x;
        colInQ[x] = 1;
      }
    }
    while (rh < rt || ch < ct) {
      while (rh < rt) {
        const y = rowQ[rh++];
        rowInQ[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          lineBuf[x] = grid[y * W + x];
          if (lineBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) return 'stuck';
        if (!this.solveLine(lineBuf.subarray(0, W), p.rows[y], lineOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (lineOut[x] !== lineBuf[x]) {
            grid[y * W + x] = lineOut[x];
            if (!colInQ[x]) {
              colQ[ct++] = x;
              colInQ[x] = 1;
            }
          }
        }
      }
      while (ch < ct) {
        const x = colQ[ch++];
        colInQ[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          lineBuf[y] = grid[y * W + x];
          if (lineBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) return 'stuck';
        if (!this.solveLine(lineBuf.subarray(0, H), p.cols[x], lineOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (lineOut[y] !== lineBuf[y]) {
            grid[y * W + x] = lineOut[y];
            if (!rowInQ[y]) {
              rowQ[rt++] = y;
              rowInQ[y] = 1;
            }
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verify(this.p, grid) ? 'solved' : 'contradiction';
  }

  countUnknown(grid) {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
    return n;
  }

  // Trial: copy grid, set one cell, propagate from that cell's row/col only.
  trial(grid, cell, value) {
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(this.H);
    const dc = new Uint8Array(this.W);
    dr[(cell / this.W) | 0] = 1;
    dc[cell % this.W] = 1;
    return { grid: g, status: this.propagate(g, dr, dc) };
  }

  // Cell probing: each unknown cell tried both ways; a contradicting value is ruled
  // out, cells both trials agree on are kept. Passes until nothing moves, the
  // budget is spent, or `maxTrials` unknown cells have been tried (a cap keeps
  // a probe call cheap on big grids; later rounds probe the cells it skipped,
  // since decided cells are free to skip). Returns the propagate-style status.
  probe(grid, maxTrials = Infinity) {
    let status = this.propagate(grid);
    if (status !== 'stuck') return status;
    let tried = 0;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work > this.budget) return 'stuck';
        if (++tried > maxTrials) return 'stuck';
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              changed = true;
            }
          }
          if (changed) {
            const r = this.propagate(grid);
            if (r !== 'stuck') return r;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  // Line marginals under per-cell priors p (prob filled): posterior prob each cell
  // is filled, conditioned on the line's clue. Forward-backward DP over placements.
  // Returns null when no placement has positive weight (contradiction).
  lineMarginals(clue, p, out) {
    const L = p.length;
    const k = clue.length;
    const { fwdF: F, bwdF: B, diff, pp } = this;
    const W1 = L + 1;
    const W2 = L + 2;
    // Prefix products of p, so a block's weight is one division, not O(len).
    pp[0] = 1;
    for (let i = 0; i < L; i++) pp[i + 1] = pp[i] * p[i];
    // Same scratch-reuse rule as solveLine: zero the DP cells never written.
    for (let j = 1; j <= k; j++) F[j * W1] = 0;
    for (let j = 0; j < k; j++) B[j * W2 + L] = 0;
    F[0] = 1;
    for (let i = 1; i <= L; i++) F[i] = F[i - 1] * (1 - p[i - 1]);
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let v = F[base + i - 1] * (1 - p[i - 1]);
        const s = i - len;
        if (s >= 0) {
          const block = pp[i] / pp[s];
          if (j === 1) v += block * (s === 0 ? 1 : F[s]);
          else if (s >= 1) v += block * F[prev + s - 1] * (1 - p[s - 1]);
        }
        F[base + i] = v;
      }
    }
    const Z = F[k * W1 + L];
    if (!(Z > 0)) return false;
    B[k * W2 + L] = 1;
    for (let i = L - 1; i >= 0; i--) B[k * W2 + i] = B[k * W2 + i + 1] * (1 - p[i]);
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let v = B[base + i + 1] * (1 - p[i]);
        const e = i + len;
        if (e <= L) {
          const block = pp[e] / pp[i];
          if (j === k - 1) v += block * B[k * W2 + e];
          else if (e < L) v += block * (1 - p[e]) * B[next + e + 1];
        }
        B[base + i] = v;
      }
    }
    diff.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        const block = pp[s + len] / pp[s];
        let pre;
        if (j === 0) pre = s === 0 ? 1 : F[s];
        else pre = s >= 1 ? F[j * W1 + s - 1] * (1 - p[s - 1]) : 0;
        if (!pre) continue;
        const e = s + len;
        let suf;
        if (j === k - 1) suf = B[k * W2 + e];
        else suf = e < L ? (1 - p[e]) * B[(j + 1) * W2 + e + 1] : 0;
        if (!suf) continue;
        const w = pre * block * suf;
        diff[s] += w;
        diff[e] -= w;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += diff[c];
      let m = run / Z;
      out[c] = m < 0 ? 0 : m > 1 ? 1 : m;
    }
    return true;
  }

  // Belief propagation with cavity correction (loopy BP on the row/column factor
  // graph). Messages are log-odds; each factor's message to a cell is the
  // posterior log-odds given the other direction's message only, so evidence is
  // never double-counted. Decided cells are clamped in the priors. Returns the
  // beliefs, or null when a line has no consistent placement.
  bp(grid) {
    const { W, H, p } = this;
    const N = W * H;
    let filled = 0;
    for (const r of p.rows) for (const v of r) filled += v;
    const dens = Math.min(0.98, Math.max(0.02, filled / N));
    const priorLo = Math.log(dens / (1 - dens));
    // Fresh messages every call: warm-starting from the previous round's
    // messages was tried and landed loopy BP on worse fixed points on some
    // puzzles (practice i008 went from solved to budget-exhausted), so each
    // round re-propagates from zero. It costs a few more iterations per
    // round and keeps the beliefs trustworthy.
    const Lr = new Float64Array(N);
    const Lc = new Float64Array(N);
    const sig = (x) => 1 / (1 + Math.exp(-x));
    const clampLo = (x) => (x < -7 ? -7 : x > 7 ? 7 : x);
    const costPerIter = 4 * (W + H); // one float line DP costs ~4x a boolean one
    for (let it = 0; it < 12; it++) {
      if (this.work + costPerIter > this.budget) break;
      this.work += costPerIter;
      let maxCh = 0;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          this.prior[x] = grid[i] === FILLED ? 0.999 : grid[i] === EMPTY ? 0.001 : sig(clampLo(Lc[i] + priorLo));
        }
        if (!this.lineMarginals(p.rows[y], this.prior.subarray(0, W), this.marg)) return null;
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          const mc = Math.min(1 - 1e-6, Math.max(1e-6, this.marg[x]));
          const nw = clampLo(Math.log(mc / (1 - mc)) - (Lc[i] + priorLo));
          maxCh = Math.max(maxCh, Math.abs(nw - Lr[i]));
          Lr[i] = 0.5 * Lr[i] + 0.5 * nw;
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          this.prior[y] = grid[i] === FILLED ? 0.999 : grid[i] === EMPTY ? 0.001 : sig(clampLo(Lr[i] + priorLo));
        }
        if (!this.lineMarginals(p.cols[x], this.prior.subarray(0, H), this.marg)) return null;
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          const mc = Math.min(1 - 1e-6, Math.max(1e-6, this.marg[y]));
          const nw = clampLo(Math.log(mc / (1 - mc)) - (Lr[i] + priorLo));
          maxCh = Math.max(maxCh, Math.abs(nw - Lc[i]));
          Lc[i] = 0.5 * Lc[i] + 0.5 * nw;
        }
      }
      if (maxCh < 0.01) break;
    }
    const b = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      b[i] = grid[i] === FILLED ? 0.999 : grid[i] === EMPTY ? 0.001 : sig(clampLo(Lr[i] + Lc[i] + priorLo));
    }
    return b;
  }

  // BP-guided decimation: fix the `batchSize` cells BP is surest about, re-propagate,
  // re-run BP, repeat. A batch that contradicts is halved until one fits (or a
  // single cell is flipped). Returns the propagate-style status.
  decimate(grid, batchSize) {
    for (let round = 0; round < 25; round++) {
      let status = this.propagate(grid);
      if (status !== 'stuck') return status;
      const beliefs = this.bp(grid);
      if (beliefs === null) return 'contradiction';
      // Candidates, most extreme first.
      const cand = [];
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const e = Math.abs(beliefs[i] - 0.5);
        if (e > 0.49) cand.push([e, i, beliefs[i] > 0.5 ? FILLED : EMPTY]);
      }
      if (cand.length === 0) return 'stuck';
      cand.sort((a, b) => b[0] - a[0]);
      // Try the top batchSize cells, then halves, until one fits.
      let batch = cand.slice(0, batchSize);
      let fitted = false;
      while (batch.length > 0) {
        const saved = grid.slice();
        for (const [, i, v] of batch) grid[i] = v;
        const r = this.propagate(grid);
        if (r !== 'contradiction') {
          fitted = true;
          if (r === 'solved') return 'solved';
          break;
        }
        grid.set(saved);
        if (batch.length === 1) {
          // Single most-extreme cell contradicts in its likely direction: flip it.
          const [, i, v] = batch[0];
          grid[i] = v === FILLED ? EMPTY : FILLED;
          const r2 = this.propagate(grid);
          if (r2 === 'contradiction') {
            grid.set(saved);
            return 'contradiction';
          }
          fitted = true;
          if (r2 === 'solved') return 'solved';
          break;
        }
        batch = batch.slice(0, Math.max(1, (batch.length / 2) | 0));
      }
      if (!fitted) return 'stuck';
      // Probe the state the batch left: it settles the cells the batch made
      // forced and exposes a wrong BP guess early, before later batches build
      // on it. Probing costs one trial propagate per unknown cell, so on a
      // big residual it burns the whole budget for almost nothing — only
      // probe when the residual is small enough for it to be cheap (the
      // endgame, where it matters most); otherwise the propagate above has
      // already settled everything line solving can force.
      const pr = this.countUnknown(grid) <= 500 ? this.probe(grid) : 'stuck';
      if (pr === 'solved') return 'solved';
      if (pr === 'contradiction') return 'contradiction';
    }
    return this.propagate(grid);
  }

  // Depth-first search over the residual, BP beliefs ordering the values.
  // `beliefs` may be null (then FILLED is tried first). Node budget via this.work.
  dfs(grid, beliefs) {
    const status = this.propagate(grid);
    if (status !== 'stuck') return status;
    if (this.work > this.budget) return 'stuck';
    // Branch cell: unknown cell BP is most sure about (else first unknown of the
    // line with the fewest unknowns).
    let cell = -1;
    if (beliefs) {
      let best = -1;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const e = Math.abs(beliefs[i] - 0.5);
        if (e > best) {
          best = e;
          cell = i;
        }
      }
    }
    if (cell < 0) cell = this.branchCell(grid);
    if (cell < 0) return 'contradiction';
    const first = beliefs && beliefs[cell] < 0.5 ? EMPTY : FILLED;
    for (const v of [first, first === FILLED ? EMPTY : FILLED]) {
      const g = grid.slice();
      g[cell] = v;
      const r = this.dfs(g, beliefs);
      if (r === 'solved') {
        grid.set(g);
        return 'solved';
      }
      if (r === 'contradiction') continue;
      return 'stuck'; // budget spent deeper down
    }
    return 'contradiction';
  }

  branchCell(grid) {
    const { W, H } = this;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  solve() {
    const { W, H } = this;
    const N = W * H;
    const grid = new Int8Array(N);
    let status = this.propagate(grid);
    if (status === 'solved') return { grid, solved: true, work: this.work };
    // Probing pays on small/medium puzzles; on big ones it settles almost nothing
    // for a large work cost, so BP takes over there instead.
    if (N <= 2500 && status === 'stuck') {
      status = this.probe(grid);
      if (status === 'solved') return { grid, solved: true, work: this.work };
    }
    if (status === 'stuck') {
      // Last sound state: propagate + probe only make deductions every
      // placement agrees on, so this grid is still satisfiable. Decimation
      // below only guesses, and a wrong guess can poison the grid in a way
      // line solving cannot see — the DFS retry falls back to here.
      const sound = grid.slice();
      // Decimation is a heuristic: cap its share of the budget so a complete
      // DFS still gets a real budget on the residual it leaves behind.
      const fullBudget = this.budget;
      this.budget = Math.floor(fullBudget * 0.55);
      const saved = grid.slice();
      status = this.decimate(grid, 100);
      if (status === 'solved') return { grid, solved: true, work: this.work };
      if (status === 'contradiction' && this.work < this.budget) {
        grid.set(saved);
        status = this.decimate(grid, 10);
        if (status === 'solved') return { grid, solved: true, work: this.work };
      }
      this.budget = fullBudget;
      if (status === 'contradiction') {
        grid.set(saved);
        status = 'stuck';
      }
      if (status === 'stuck') {
        const beliefs = this.work < this.budget ? this.bp(grid) : null;
        const r = this.dfs(grid, beliefs);
        if (r === 'solved') return { grid, solved: true, work: this.work };
        if (r === 'contradiction' && this.work < this.budget) {
          // The decimated grid is unsatisfiable: a guessed batch was wrong.
          // Restart the search from the last sound state with what is left.
          grid.set(sound);
          const beliefs2 = this.work < this.budget ? this.bp(grid) : null;
          const r2 = this.dfs(grid, beliefs2);
          if (r2 === 'solved') return { grid, solved: true, work: this.work };
        }
      }
      return { grid, solved: verify(this.p, grid) && this.countUnknown(grid) === 0, work: this.work };
    }
    // Unsolved: return the partial grid (unknowns written as empty) so the answer
    // is always in the stated format.
    return { grid, solved: verify(this.p, grid) && this.countUnknown(grid) === 0, work: this.work };
  }
}

// ---------------------------------------------------------------------------
// Whole-set driver. Budgets are deterministic work counts shared across the set:
// small puzzles solve cheaply and leave their share for the big ones.
// ---------------------------------------------------------------------------

function budgetFor(puzzle, remaining, puzzlesLeft) {
  const N = puzzle.W * puzzle.H;
  // Generous per-puzzle cap, scaled by size; the shared pool bounds the total.
  const cap = N <= 800 ? 40000 : N <= 2500 ? 120000 : 180000;
  return Math.min(cap, Math.max(20000, Math.floor(remaining / puzzlesLeft) * 2));
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.H; y++) {
    let row = '';
    for (let x = 0; x < puzzle.W; x++) row += grid[y * puzzle.W + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();

// Total deterministic work pool for the set. Calibrated so the whole run stays
// well inside the 60 s wall on this machine and on a slower grader machine:
// worst case is ~600k work units, and one unit costs at most ~30 µs even for
// the float BP line DP (charged 4x), so the whole set finishes in ~15 s here
// and stays inside 60 s even at 3-4x slower hardware. Budgets are work counts,
// never wall-clock reads, so two executions write identical bytes.
const TOTAL_BUDGET = 600000;
let remaining = TOTAL_BUDGET;
for (let k = 0; k < ids.length; k++) {
  const id = ids[k];
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const budget = budgetFor(puzzle, remaining, ids.length - k);
  const solver = new Solver(puzzle, budget);
  const { grid, solved } = solver.solve();
  remaining -= solver.work;
  if (remaining < 0) remaining = 0;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
  // Diagnostics on stderr only (stdout stays clean); the grader reads files.
  console.error(`${id} ${puzzle.W}x${puzzle.H} solved=${solved} work=${solver.work} remaining=${remaining}`);
}
