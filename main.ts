// Nonogram solver v4: row-profile beam search over column automaton states.
// Deterministic: no wall-clock or randomness in any decision.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---- Per-line precomputation -------------------------------------------------
interface LineInfo {
  n: number;
  S: number;
  transE: Int32Array;
  transF: Int32Array;
  accept: Uint8Array;
  fwd: Uint8Array[];   // scratch, reused across calls (calls are sequential)
  bwd: Uint8Array[];   // scratch
  actF: number[][];    // scratch active-state lists (forward)
  cntA: Float64Array;  // scratch path counts (current position)
  cntB: Float64Array;  // scratch path counts (next position)
  lastCount: number;   // completions consistent with the values at the last solve
  line: Int8Array;     // scratch line values
  out: Int8Array;      // scratch line deductions
}

function makeLine(blocks: number[], n: number): LineInfo {
  const m = blocks.length;
  let maxRun = 0;
  for (const b of blocks) if (b > maxRun) maxRun = b;
  const W1 = maxRun + 1;
  const S = (m + 1) * W1;
  const transE = new Int32Array(S).fill(-1);
  const transF = new Int32Array(S).fill(-1);
  const accept = new Uint8Array(S);
  for (let b = 0; b <= m; b++) {
    for (let k = 0; k <= maxRun; k++) {
      if (k > 0 && (b >= m || k > blocks[b])) continue; // invalid state
      const s = b * W1 + k;
      if (k === 0) transE[s] = s;
      else if (k === blocks[b]) transE[s] = (b + 1) * W1;
      if (b < m && k < blocks[b]) transF[s] = s + 1;
    }
  }
  accept[m * W1] = 1;
  if (m > 0) accept[(m - 1) * W1 + blocks[m - 1]] = 1;
  const fwd: Uint8Array[] = [];
  const bwd: Uint8Array[] = [];
  const actF: number[][] = [];
  for (let i = 0; i <= n; i++) {
    fwd.push(new Uint8Array(S));
    bwd.push(new Uint8Array(S));
    actF.push([]);
  }
  return {
    n, S, transE, transF, accept, fwd, bwd, actF,
    cntA: new Float64Array(S), cntB: new Float64Array(S),
    lastCount: 0, line: new Int8Array(n), out: new Int8Array(n),
  };
}

// Deduce forced cells of one line and count its completions.
// info.line holds current values; deductions go to info.out. Returns false on contradiction.
function lineSolve(info: LineInfo): boolean {
  const { n, S, transE, transF, accept, fwd, bwd, actF, line, out } = info;
  let cntCur = info.cntA;
  let cntNxt = info.cntB;
  for (let i = 0; i <= n; i++) {
    fwd[i].fill(0);
    bwd[i].fill(0);
    actF[i].length = 0;
  }
  cntCur.fill(0);
  fwd[0][0] = 1;
  actF[0].push(0);
  cntCur[0] = 1;
  for (let i = 0; i < n; i++) {
    const v = line[i];
    const cur = actF[i];
    const nxt = actF[i + 1];
    const fNext = fwd[i + 1];
    cntNxt.fill(0);
    for (let j = 0; j < cur.length; j++) {
      const s = cur[j];
      const cs = cntCur[s];
      if (v !== 1) {
        const t = transE[s];
        if (t >= 0) {
          if (!fNext[t]) { fNext[t] = 1; nxt.push(t); }
          cntNxt[t] = Math.min(COUNT_CAP, cntNxt[t] + cs);
        }
      }
      if (v !== 0) {
        const t = transF[s];
        if (t >= 0) {
          if (!fNext[t]) { fNext[t] = 1; nxt.push(t); }
          cntNxt[t] = Math.min(COUNT_CAP, cntNxt[t] + cs);
        }
      }
    }
    if (nxt.length === 0) { info.lastCount = 0; return false; }
    const tmp = cntCur; cntCur = cntNxt; cntNxt = tmp;
  }
  let total = 0;
  const bEnd = bwd[n];
  for (let s = 0; s < S; s++) {
    if (accept[s] && fwd[n][s]) { bEnd[s] = 1; total += cntCur[s]; }
  }
  info.lastCount = Math.min(COUNT_CAP, total);
  if (total === 0) return false;
  for (let i = n - 1; i >= 0; i--) {
    const v = line[i];
    const cur = actF[i];
    const bNext = bwd[i + 1];
    const bCur = bwd[i];
    let anyOk = false;
    for (let j = 0; j < cur.length; j++) {
      const s = cur[j];
      let ok = false;
      if (v !== 1) { const t = transE[s]; if (t >= 0 && bNext[t]) ok = true; }
      if (!ok && v !== 0) { const t = transF[s]; if (t >= 0 && bNext[t]) ok = true; }
      if (ok) { bCur[s] = 1; anyOk = true; }
    }
    if (!anyOk) { info.lastCount = 0; return false; }
  }
  for (let i = 0; i < n; i++) {
    const cur = actF[i];
    const bNext = bwd[i + 1];
    let canE = false;
    let canF = false;
    for (let j = 0; j < cur.length && !(canE && canF); j++) {
      const s = cur[j];
      if (!canE) { const t = transE[s]; if (t >= 0 && bNext[t]) canE = true; }
      if (!canF) { const t = transF[s]; if (t >= 0 && bNext[t]) canF = true; }
    }
    if (!canE && !canF) { info.lastCount = 0; return false; }
    out[i] = canE && canF ? -1 : canF ? 1 : 0;
  }
  return true;
}

// Enumerate placements of a line from the fwd/bwd tables of its last solve.
// info.line must hold the values that solve used. At most `cap` placements.
function enumeratePlacements(info: LineInfo, cap: number): Int8Array[] {
  const { n, transE, transF, accept, bwd, line } = info;
  const results: Int8Array[] = [];
  const acc = new Int8Array(n);
  const walk = (pos: number, state: number): void => {
    if (results.length >= cap) return;
    if (pos === n) {
      if (accept[state]) results.push(Int8Array.from(acc));
      return;
    }
    const v = line[pos];
    if (v !== 1) {
      const t = transE[state];
      if (t >= 0 && bwd[pos + 1][t]) { acc[pos] = 0; walk(pos + 1, t); }
    }
    if (v !== 0) {
      const t = transF[state];
      if (t >= 0 && bwd[pos + 1][t]) { acc[pos] = 1; walk(pos + 1, t); }
    }
  };
  walk(0, 0);
  return results;
}

// ---- Row-profile DFS solver ---------------------------------------------------
// Rows are assigned top to bottom. A row placement must follow the row's own
// automaton and drive every column's automaton through a transition that can
// still be completed in the rows left (cntFree > 0). Placements are generated
// lazily in freedom order (the value leaving a column more completions first),
// in sorted chunks. Fully deterministic.
interface ColInfo {
  info: LineInfo;
  cntFree: Float64Array[]; // [pos][state] completions of rows pos..H-1 from state
}

function makeCol(blocks: number[], H: number): ColInfo {
  const info = makeLine(blocks, H);
  const { S, transE, transF, accept } = info;
  const cntFree: Float64Array[] = [];
  for (let i = 0; i <= H; i++) cntFree.push(new Float64Array(S));
  for (let s = 0; s < S; s++) cntFree[H][s] = accept[s] ? 1 : 0;
  for (let pos = H - 1; pos >= 0; pos--) {
    const cur = cntFree[pos];
    const nxt = cntFree[pos + 1];
    for (let s = 0; s < S; s++) {
      let total = 0;
      const te = transE[s];
      if (te >= 0) total += nxt[te];
      const tf = transF[s];
      if (tf >= 0) total += nxt[tf];
      cur[s] = Math.min(1e9, total);
    }
  }
  return { info, cntFree };
}

interface RowInfo {
  info: LineInfo;
  bwdOk: Uint8Array[]; // [pos][state] the row can still be completed
}

function makeRow(blocks: number[], W: number): RowInfo {
  const info = makeLine(blocks, W);
  const { S, transE, transF, accept } = info;
  const bwdOk: Uint8Array[] = [];
  for (let i = 0; i <= W; i++) bwdOk.push(new Uint8Array(S));
  for (let s = 0; s < S; s++) bwdOk[W][s] = accept[s];
  for (let pos = W - 1; pos >= 0; pos--) {
    const cur = bwdOk[pos];
    const nxt = bwdOk[pos + 1];
    for (let s = 0; s < S; s++) {
      let ok = 0;
      const te = transE[s];
      if (te >= 0 && nxt[te]) ok = 1;
      const tf = transF[s];
      if (!ok && tf >= 0 && nxt[tf]) ok = 1;
      cur[s] = ok;
    }
  }
  return { info, bwdOk };
}

interface Expansion { placement: Int8Array; nextStates: Int32Array; delta: number }

function* expandRowGen(
  row: RowInfo,
  cols: ColInfo[],
  states: Int32Array,
  r: number,
  flip: boolean,
): Generator<Expansion, void, undefined> {
  const W = states.length;
  const { info, bwdOk } = row;
  const { transE, transF } = info;
  const placement = new Int8Array(W);
  const nextStates = new Int32Array(W);
  function* walk(c: number, rowState: number, delta: number): Generator<Expansion, void, undefined> {
    if (c === W) {
      if (info.accept[rowState]) {
        yield { placement: Int8Array.from(placement), nextStates: Int32Array.from(nextStates), delta };
      }
      return;
    }
    const col = cols[c];
    const cs = states[c];
    const freeNext = col.cntFree[r + 1];
    const rtE = transE[rowState];
    const rtF = transF[rowState];
    const ctE = rtE >= 0 ? col.info.transE[cs] : -1;
    const ctF = rtF >= 0 ? col.info.transF[cs] : -1;
    const freeE = ctE >= 0 ? freeNext[ctE] : 0;
    const freeF = ctF >= 0 ? freeNext[ctF] : 0;
    let fillFirst = freeF > freeE;
    if (flip) fillFirst = !fillFirst;
    for (let pass = 0; pass < 2; pass++) {
      const fill = pass === 0 ? fillFirst : !fillFirst;
      if (fill) {
        if (rtF >= 0 && ctF >= 0 && freeF > 0 && bwdOk[c + 1][rtF]) {
          placement[c] = 1;
          nextStates[c] = ctF;
          yield* walk(c + 1, rtF, delta + Math.log(freeF));
        }
      } else {
        if (rtE >= 0 && ctE >= 0 && freeE > 0 && bwdOk[c + 1][rtE]) {
          placement[c] = 0;
          nextStates[c] = ctE;
          yield* walk(c + 1, rtE, delta + Math.log(freeE));
        }
      }
    }
  }
  yield* walk(0, 0, 0);
}

interface DfsBudget { nodes: number; left: number }

function dfs(
  rows: RowInfo[],
  cols: ColInfo[],
  W: number,
  H: number,
  r: number,
  states: Int32Array,
  chosen: Int8Array[],
  budget: DfsBudget,
  flip: boolean,
): boolean {
  if (r === H) return true;
  if (budget.left-- <= 0) return false;
  budget.nodes++;
  const gen = expandRowGen(rows[r], cols, states, r, flip);
  const CHUNK = 96;
  for (;;) {
    const chunk: Expansion[] = [];
    for (let i = 0; i < CHUNK; i++) {
      const nx = gen.next();
      if (nx.done) break;
      chunk.push(nx.value);
    }
    if (chunk.length === 0) return false;
    chunk.sort((a, b) => b.delta - a.delta);
    for (const ex of chunk) {
      chosen[r] = ex.placement;
      if (dfs(rows, cols, W, H, r + 1, ex.nextStates, chosen, budget, flip)) return true;
      if (budget.left <= 0) return false;
    }
  }
}

function solveDfs(W: number, H: number, rowClues: number[][], colClues: number[][], flip: boolean, nodeBudget: number): Int8Array | null {
  const rows = rowClues.map((cl) => makeRow(cl, W));
  const cols = colClues.map((cl) => makeCol(cl, H));
  const chosen: Int8Array[] = new Array(H);
  const budget: DfsBudget = { nodes: 0, left: nodeBudget };
  const ok = dfs(rows, cols, W, H, 0, new Int32Array(W), chosen, budget, flip);
  if (!ok) return null;
  const grid = new Int8Array(W * H);
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) grid[r * W + c] = chosen[r][c];
  return grid;
}

function verifyGrid(W: number, H: number, rowClues: number[][], colClues: number[][], cells: Int8Array): boolean {
  const eq = (a: number[], b: number[]) => a.length === b.length && a.every((x, i) => x === b[i]);
  for (let r = 0; r < H; r++) {
    const cl: number[] = [];
    let run = 0;
    for (let c = 0; c < W; c++) {
      if (cells[r * W + c] === 1) run++;
      else if (run > 0) { cl.push(run); run = 0; }
    }
    if (run > 0) cl.push(run);
    if (!eq(cl, rowClues[r])) return false;
  }
  for (let c = 0; c < W; c++) {
    const cl: number[] = [];
    let run = 0;
    for (let r = 0; r < H; r++) {
      if (cells[r * W + c] === 1) run++;
      else if (run > 0) { cl.push(run); run = 0; }
    }
    if (run > 0) cl.push(run);
    if (!eq(cl, colClues[c])) return false;
  }
  return true;
}

// ---- Main (final solver) ------------------------------------------------------
// Strategy: exact row-by-row DFS over column automaton states (placements are
// generated lazily in column-freedom order). Each instance gets two attempts
// (normal and flipped value preference) with node budgets by size, under one
// global node budget so the whole set stays within the time limit on any draw.
// Fully deterministic: budgets are node counts, never wall-clock.
const GLOBAL_NODE_BUDGET = 650000;
let globalLeft = GLOBAL_NODE_BUDGET;

interface Job { id: string; W: number; H: number; rowClues: number[][]; colClues: number[][] }
const jobs: Job[] = [];
for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const lines = text.split('\n').filter((s) => s.length > 0);
  const [W, H] = lines[0]!.split(' ').map(Number) as [number, number];
  const parseClue = (s: string): number[] => (s.trim() === '0' ? [] : s.trim().split(' ').map(Number));
  const rowClues: number[][] = [];
  const colClues: number[][] = [];
  for (let r = 0; r < H; r++) rowClues.push(parseClue(lines[1 + r]!));
  for (let c = 0; c < W; c++) colClues.push(parseClue(lines[1 + H + c]!));
  jobs.push({ id, W, H, rowClues, colClues });
}
jobs.sort((a, b) => a.W * a.H - b.W * b.H || (a.id < b.id ? -1 : 1));

for (const job of jobs) {
  const { id, W, H, rowClues, colClues } = job;
  const maxDim = Math.max(W, H);
  const perAttempt = maxDim <= 30 ? 100000 : maxDim <= 50 ? 80000 : 30000;
  let grid: Int8Array | null = null;
  for (const flip of [false, true]) {
    if (grid || globalLeft <= 0) break;
    const rows = rowClues.map((cl) => makeRow(cl, W));
    const cols = colClues.map((cl) => makeCol(cl, H));
    const chosen: Int8Array[] = new Array(H);
    const budget: DfsBudget = { nodes: 0, left: Math.min(perAttempt, globalLeft) };
    const ok = dfs(rows, cols, W, H, 0, new Int32Array(W), chosen, budget, flip);
    globalLeft -= budget.nodes;
    if (ok) {
      const flat = new Int8Array(W * H);
      for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) flat[r * W + c] = chosen[r][c];
      if (verifyGrid(W, H, rowClues, colClues, flat)) grid = flat;
    }
  }
  if (!grid) grid = new Int8Array(W * H); // format-valid fallback (all empty)
  const rowsOut: string[] = [];
  for (let r = 0; r < H; r++) {
    let s = '';
    for (let c = 0; c < W; c++) s += grid[r * W + c] === 1 ? '#' : '.';
    rowsOut.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rowsOut.join('\n') + '\n');
}
