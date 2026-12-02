// Nonogram solver — @yutulboy — "Cell MRV Search — exact lines, hardest cell first"
// DFS sel tunggal + MRV + forward checking di atas exact line solver (DP maju/mundur).
// Ditulis dari nol di sesi ini. Deterministik mutlak: tanpa jam, tanpa acak;
// anggaran kerja = node budget per instance, bukan wall clock.
// I/O: baca /input/<id>/puzzle.txt (atau MAKEFUN_INPUT_DIR), tulis
// /output/<id>/solution.txt (atau MAKEFUN_OUTPUT_DIR) untuk semua 10 instance;
// puzzle tak selesai dijawab grid parsial (unknown -> '.').
// v2: cache hasil line-solve per state garis (dipakai ulang antar node DFS),
// MRV = sel yang (penempatan baris x penempatan kolom) terkecil, urutan nilai
// = mayoritas penempatan (value ordering deterministik dari hitungan DP).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Varian duel akun ini: 'A' = MRV sel (baris+kolom, placement-count),
// 'B' = baris paling terkekang lalu sel pertama unknown di baris itu.
// Pemenang duel = 'A'.
const VARIANT = 'A';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;
const COUNT_CAP = 1e9;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const head = (lines[0] ?? '').trim().split(/\s+/);
  const width = Number(head[0]);
  const height = Number(head[1]);
  const clue = (s: string | undefined): number[] => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < height; r++) rows.push(clue(lines[1 + r]));
  for (let c = 0; c < width; c++) cols.push(clue(lines[1 + height + c]));
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// Exact line solver (DP maju/mundur) + hitungan jumlah penempatan.
// st: Int8Array panjang n, -1 unknown / 0 kosong / 1 isi.
// Return null bila kontradiksi; bila tidak, { state, total } dengan state =
// string panjang n ('.', '#', '?') sesudah semua sel pasti ditetapkan,
// total = jumlah penempatan konsisten (dibatasi COUNT_CAP).
// ---------------------------------------------------------------------------
interface LineResult {
  state: string;
  total: number;
}

// Exact line solver (DP maju/mundur) + hitungan jumlah penempatan.
// Dipanggil sebagai method Solver memakai scratch buffer bersama (tidak ada
// pemanggilan bersarang) supaya tanpa alokasi per garis.
// st: Int8Array panjang n, -1 unknown / 0 kosong / 1 isi.
// Return null bila kontradiksi; bila tidak, { state, total } dengan state =
// string panjang n ('.', '#', '?') sesudah semua sel pasti ditetapkan,
// total = jumlah penempatan konsisten (dibatasi COUNT_CAP).
function analyzeLineScratch(
  clue: number[], st: Int8Array,
  B: Uint8Array, F: Uint8Array, CF: Float64Array,
  canEmpty: Uint8Array, canFill: Uint8Array, prefZero: Int16Array,
): LineResult | null {
  const n = st.length;
  const k = clue.length;
  const W = k + 1;
  const at = (i: number, j: number): number => i * W + j;
  // Nol-kan scratch (baris B[0][j>0] & F[n][j<k] dibaca tapi tak ditulis loop).
  B.fill(0);
  F.fill(0);
  CF.fill(0);
  for (let i = 0; i < n; i++) prefZero[i + 1] = prefZero[i] + (st[i] === EMPTY ? 1 : 0);
  const noEmpty = (a: number, b: number): boolean => prefZero[b]! - prefZero[a]! === 0;
  B[at(0, 0)] = 1;
  for (let i = 1; i <= n; i++) {
    B[at(i, 0)] = st[i - 1] !== FILLED && B[at(i - 1, 0)] ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      let v = 0;
      if (st[i - 1] !== FILLED && B[at(i - 1, j)]) {
        v = 1;
      } else {
        const b = clue[j - 1]!;
        if (i >= b && noEmpty(i - b, i)) {
          const pre = i - b - 1;
          const preOk = pre < 0
            ? j - 1 === 0
            : st[pre] !== FILLED && B[at(pre, j - 1)];
          if (preOk) v = 1;
        }
      }
      B[at(i, j)] = v;
    }
  }
  F[at(n, k)] = 1;
  for (let i = n - 1; i >= 0; i--) {
    F[at(i, k)] = st[i] !== FILLED && F[at(i + 1, k)] ? 1 : 0;
    for (let j = 0; j < k; j++) {
      let v = 0;
      if (st[i] !== FILLED && F[at(i + 1, j)]) {
        v = 1;
      } else {
        const b = clue[j]!;
        if (i + b <= n && noEmpty(i, i + b)) {
          if (i + b === n) {
            if (j + 1 === k) v = 1;
          } else if (st[i + b] !== FILLED && F[at(i + b + 1, j + 1)]) {
            v = 1;
          }
        }
      }
      F[at(i, j)] = v;
    }
  }
  if (!B[at(n, k)]) return null;
  canEmpty.fill(0);
  canFill.fill(0);
  for (let i = 0; i < n; i++) {
    if (st[i] === FILLED) { canFill[i] = 1; continue; }
    if (st[i] === EMPTY) { canEmpty[i] = 1; continue; }
    for (let j = 0; j <= k; j++) {
      if (B[at(i, j)] && F[at(i + 1, j)]) { canEmpty[i] = 1; break; }
    }
  }
  for (let j = 0; j < k; j++) {
    const b = clue[j]!;
    for (let p = 0; p + b <= n; p++) {
      if (!noEmpty(p, p + b)) continue;
      if (p > 0 && st[p - 1] === FILLED) continue;
      if (!B[at(p, j)]) continue;
      let afterOk = false;
      if (p + b === n) afterOk = j + 1 === k;
      else if (st[p + b] !== FILLED && F[at(p + b + 1, j + 1)]) afterOk = true;
      if (!afterOk) continue;
      for (let t = p; t < p + b; t++) canFill[t] = 1;
    }
  }
  CF[at(n, k)] = 1;
  for (let i = n - 1; i >= 0; i--) {
    CF[at(i, k)] = st[i] !== FILLED ? CF[at(i + 1, k)] : 0;
    for (let j = 0; j < k; j++) {
      let v = 0;
      if (st[i] !== FILLED) v += CF[at(i + 1, j)]!;
      const b = clue[j]!;
      if (i + b <= n && noEmpty(i, i + b)) {
        if (i + b === n) {
          if (j + 1 === k) v += 1;
        } else if (st[i + b] !== FILLED) {
          v += CF[at(i + b + 1, j + 1)]!;
        }
      }
      CF[at(i, j)] = v > COUNT_CAP ? COUNT_CAP : v;
    }
  }
  const total = CF[at(0, 0)]!;
  let out = '';
  for (let i = 0; i < n; i++) {
    if (st[i] === FILLED) out += '#';
    else if (st[i] === EMPTY) out += '.';
    else if (!canEmpty[i] && !canFill[i]) return null;
    else if (canFill[i] && !canEmpty[i]) out += '#';
    else if (canEmpty[i] && !canFill[i]) out += '.';
    else out += '?';
  }
  return { state: out, total };
}

// Hitung berapa penempatan yang mengisi sel idx (untuk urutan nilai mayoritas).
function fillCount(clue: number[], st: Int8Array, idx: number): { fill: number; total: number } {
  const n = st.length;
  const k = clue.length;
  const W = k + 1;
  const at = (i: number, j: number): number => i * W + j;
  const cap = (v: number): number => (v > COUNT_CAP ? COUNT_CAP : v);
  const CB = new Float64Array((n + 1) * W);
  const CF = new Float64Array((n + 1) * W);
  const pz = new Int16Array(n + 1);
  for (let i = 0; i < n; i++) pz[i + 1] = pz[i] + (st[i] === EMPTY ? 1 : 0);
  const noEmpty = (a: number, b: number): boolean => pz[b]! - pz[a]! === 0;
  CB[at(0, 0)] = 1;
  for (let i = 1; i <= n; i++) {
    CB[at(i, 0)] = st[i - 1] !== FILLED ? CB[at(i - 1, 0)] : 0;
    for (let j = 1; j <= k; j++) {
      let v = 0;
      if (st[i - 1] !== FILLED) v += CB[at(i - 1, j)];
      const b = clue[j - 1]!;
      if (i >= b) {
        const ok = noEmpty(i - b, i);
        if (ok) {
          const pre = i - b - 1;
          if (pre < 0) {
            if (j - 1 === 0) v += 1;
          } else if (st[pre] !== FILLED) {
            v += CB[at(pre, j - 1)];
          }
        }
      }
      CB[at(i, j)] = cap(v);
    }
  }
  CF[at(n, k)] = 1;
  for (let i = n - 1; i >= 0; i--) {
    CF[at(i, k)] = st[i] !== FILLED ? CF[at(i + 1, k)] : 0;
    for (let j = 0; j < k; j++) {
      let v = 0;
      if (st[i] !== FILLED) v += CF[at(i + 1, j)];
      const b = clue[j]!;
      if (i + b <= n) {
        const ok = noEmpty(i, i + b);
        if (ok) {
          if (i + b === n) {
            if (j + 1 === k) v += 1;
          } else if (st[i + b] !== FILLED) {
            v += CF[at(i + b + 1, j + 1)];
          }
        }
      }
      CF[at(i, j)] = cap(v);
    }
  }
  const total = CF[at(0, 0)];
  let fill = 0;
  for (let j = 0; j < k; j++) {
    const b = clue[j]!;
    const pMin = Math.max(0, idx - b + 1);
    const pMax = Math.min(idx, n - b);
    for (let p = pMin; p <= pMax; p++) {
      if (!noEmpty(p, p + b)) continue;
      if (p > 0 && st[p - 1] === FILLED) continue;
      if (CB[at(p, j)] === 0) continue;
      let after = 0;
      if (p + b === n) after = j + 1 === k ? 1 : 0;
      else if (st[p + b] !== FILLED) after = CF[at(p + b + 1, j + 1)];
      if (after === 0) continue;
      fill = cap(fill + cap(CB[at(p, j)] * after));
    }
  }
  return { fill, total };
}

// ---------------------------------------------------------------------------
// Solver satu puzzle.
// ---------------------------------------------------------------------------
class Solver {
  p: Puzzle;
  w: number;
  h: number;
  grid: Int8Array;
  nodes: number;
  budget: number;
  probeTrials: number;
  cache: Map<string, LineResult | null>;
  scrB: Uint8Array;
  scrF: Uint8Array;
  scrCF: Float64Array;
  scrCanE: Uint8Array;
  scrCanF: Uint8Array;
  scrPz: Int16Array;

  constructor(p: Puzzle) {
    this.p = p;
    this.w = p.width;
    this.h = p.height;
    this.grid = new Int8Array(this.w * this.h).fill(UNKNOWN);
    this.nodes = 0;
    this.budget = 0;
    this.probeTrials = 0;
    this.cache = new Map();
    const maxLen = Math.max(p.width, p.height) + 1;
    let maxK = 1;
    for (const cl of [...p.rows, ...p.cols]) if (cl.length + 1 > maxK) maxK = cl.length + 1;
    this.scrB = new Uint8Array(maxLen * maxK);
    this.scrF = new Uint8Array(maxLen * maxK);
    this.scrCF = new Float64Array(maxLen * maxK);
    this.scrCanE = new Uint8Array(maxLen);
    this.scrCanF = new Uint8Array(maxLen);
    this.scrPz = new Int16Array(maxLen + 1);
  }

  idx(r: number, c: number): number {
    return r * this.w + c;
  }

  lineStateString(grid: Int8Array, li: number): string {
    const { w, h } = this;
    let s = '';
    if (li < h) {
      const r = li;
      for (let c = 0; c < w; c++) {
        const v = grid[this.idx(r, c)];
        s += v === FILLED ? '#' : v === EMPTY ? '.' : '?';
      }
    } else {
      const c = li - h;
      for (let r = 0; r < h; r++) {
        const v = grid[this.idx(r, c)];
        s += v === FILLED ? '#' : v === EMPTY ? '.' : '?';
      }
    }
    return s;
  }

  analyzeCached(grid: Int8Array, li: number): LineResult | null {
    const key = li + ':' + this.lineStateString(grid, li);
    const hit = this.cache.get(key);
    if (hit !== undefined) return hit;
    const { w, h, p } = this;
    let res: LineResult | null;
    if (li < h) {
      const r = li;
      const st = new Int8Array(w);
      for (let c = 0; c < w; c++) st[c] = grid[this.idx(r, c)];
      res = analyzeLineScratch(p.rows[r]!, st, this.scrB, this.scrF, this.scrCF, this.scrCanE, this.scrCanF, this.scrPz);
    } else {
      const c = li - h;
      const st = new Int8Array(h);
      for (let r = 0; r < h; r++) st[r] = grid[this.idx(r, c)];
      res = analyzeLineScratch(p.cols[c]!, st, this.scrB, this.scrF, this.scrCF, this.scrCanE, this.scrCanF, this.scrPz);
    }
    if (this.cache.size >= 120000) this.cache.clear();
    this.cache.set(key, res);
    return res;
  }

  // Selesaikan satu garis. Return -1 kontradiksi, 0 tanpa perubahan,
  // 1 ada sel ditetapkan; changedCells diisi [r, c].
  solveOneLine(grid: Int8Array, li: number, changedCells: Array<[number, number]>): number {
    const { w, h } = this;
    const res = this.analyzeCached(grid, li);
    if (res === null) return -1;
    let changed = 0;
    if (li < h) {
      const r = li;
      for (let c = 0; c < w; c++) {
        const ch = res.state[c]!;
        const cur = grid[this.idx(r, c)];
        if (cur === UNKNOWN && ch !== '?') {
          grid[this.idx(r, c)] = ch === '#' ? FILLED : EMPTY;
          changedCells.push([r, c]);
          changed = 1;
        }
      }
    } else {
      const c = li - h;
      for (let r = 0; r < h; r++) {
        const ch = res.state[r]!;
        const cur = grid[this.idx(r, c)];
        if (cur === UNKNOWN && ch !== '?') {
          grid[this.idx(r, c)] = ch === '#' ? FILLED : EMPTY;
          changedCells.push([r, c]);
          changed = 1;
        }
      }
    }
    return changed;
  }

  propagate(grid: Int8Array, seedLines: number[]): boolean {
    const { h } = this;
    const total = h + this.w;
    const inQ = new Uint8Array(total);
    const queue: number[] = [];
    const push = (li: number): void => {
      if (!inQ[li]) { inQ[li] = 1; queue.push(li); }
    };
    for (const li of seedLines) push(li);
    const changedCells: Array<[number, number]> = [];
    while (queue.length > 0) {
      const li = queue.pop()!;
      inQ[li] = 0;
      changedCells.length = 0;
      const res = this.solveOneLine(grid, li, changedCells);
      if (res === -1) return false;
      if (res === 1) {
        for (const [r, c] of changedCells) {
          push(r);
          push(h + c);
        }
      }
    }
    return true;
  }

  propagateAll(grid: Int8Array): boolean {
    const { w, h } = this;
    const all: number[] = [];
    for (let i = 0; i < h + w; i++) all.push(i);
    return this.propagate(grid, all);
  }

  isSolved(grid: Int8Array): boolean {
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
    return true;
  }

  unknownCount(grid: Int8Array): number {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
    return n;
  }

  lineTotal(grid: Int8Array, li: number): number {
    const res = this.analyzeCached(grid, li);
    return res === null ? 0 : res.total;
  }

  // Pilih sel branching.
  // A: MRV sel — unknown dengan (total penempatan baris x total penempatan
  //    kolom) terkecil; seri -> urutan baris-mayor.
  // B: baris dengan unknown paling sedikit, lalu sel unknown pertama di baris itu.
  pickCell(grid: Int8Array): number {
    const { w, h } = this;
    if (VARIANT === 'B') {
      let bestRow = -1;
      let bestUnknown = Infinity;
      for (let r = 0; r < h; r++) {
        let u = 0;
        for (let c = 0; c < w; c++) if (grid[this.idx(r, c)] === UNKNOWN) u++;
        if (u > 0 && u < bestUnknown) { bestUnknown = u; bestRow = r; }
      }
      if (bestRow < 0) return -1;
      for (let c = 0; c < w; c++) {
        if (grid[this.idx(bestRow, c)] === UNKNOWN) return this.idx(bestRow, c);
      }
      return -1;
    }
    // Varian A: total penempatan tiap garis (cache), lalu skor sel.
    const rowT = new Float64Array(h);
    const colT = new Float64Array(w);
    for (let r = 0; r < h; r++) rowT[r] = this.lineTotal(grid, r);
    for (let c = 0; c < w; c++) colT[c] = this.lineTotal(grid, h + c);
    let best = -1;
    let bestScore = Infinity;
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        if (grid[this.idx(r, c)] !== UNKNOWN) continue;
        const score = rowT[r]! * colT[c]!;
        if (score < bestScore) { bestScore = score; best = this.idx(r, c); }
      }
    }
    return best;
  }

  // Urutan nilai: coba dulu nilai mayoritas penempatan (baris+kolom).
  valueOrder(grid: Int8Array, cell: number): number[] {
    const { w, h, p } = this;
    const r = Math.floor(cell / w);
    const c = cell % w;
    const rowSt = new Int8Array(w);
    for (let cc = 0; cc < w; cc++) rowSt[cc] = grid[this.idx(r, cc)];
    const colSt = new Int8Array(h);
    for (let rr = 0; rr < h; rr++) colSt[rr] = grid[this.idx(rr, c)];
    const fr = fillCount(p.rows[r]!, rowSt, c);
    const fc = fillCount(p.cols[c]!, colSt, r);
    const fillVotes = fr.fill + fc.fill;
    const totalVotes = fr.total + fc.total;
    if (totalVotes > 0 && fillVotes * 2 >= totalVotes) return [FILLED, EMPTY];
    return [EMPTY, FILLED];
  }

  dfs(grid: Int8Array): Int8Array | null {
    if (this.isSolved(grid)) return grid;
    if (this.nodes >= this.budget) return null;
    this.nodes++;
    const cell = this.pickCell(grid);
    if (cell < 0) return null;
    const r = Math.floor(cell / this.w);
    const c = cell % this.w;
    for (const v of this.valueOrder(grid, cell)) {
      const child = grid.slice();
      child[cell] = v;
      if (!this.propagate(child, [r, this.h + c])) continue;
      const res = this.dfs(child);
      if (res) return res;
    }
    return null;
  }

  // Probing fallback (terbatas): coba sel unknown dengan kedua nilai;
  // nilai yang kontradiksi dicoret permanen. Return false bila kontradiksi
  // global. Urutan sel = MRV (skor placement-count terkecil dulu), diurutkan
  // sekali per sapuan; sapuan diulang selama ada progres (fixed point).
  // Dipakai HANYA sebagai fallback saat DFS macet — bukan mesin utama.
  probe(grid: Int8Array, maxTrials: number): boolean {
    const { w, h } = this;
    let trials = 0;
    let progress = true;
    while (progress) {
      progress = false;
      const rowT = new Float64Array(h);
      const colT = new Float64Array(w);
      for (let r = 0; r < h; r++) rowT[r] = this.lineTotal(grid, r);
      for (let c = 0; c < w; c++) colT[c] = this.lineTotal(grid, h + c);
      const cands: number[] = [];
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] === UNKNOWN) cands.push(cell);
      }
      cands.sort((a, b) => {
        const sa = rowT[Math.floor(a / w)]! * colT[a % w]!;
        const sb = rowT[Math.floor(b / w)]! * colT[b % w]!;
        return sa - sb || a - b;
      });
      for (const cell of cands) {
        if (trials >= maxTrials) return true;
        if (grid[cell] !== UNKNOWN) continue;
        const r = Math.floor(cell / w);
        const c = cell % w;
        let forced: number | null = null;
        for (const v of [FILLED, EMPTY]) {
          trials++;
          this.probeTrials++;
          const test = grid.slice();
          test[cell] = v;
          if (!this.propagate(test, [r, h + c])) { forced = v === FILLED ? EMPTY : FILLED; break; }
          if (trials >= maxTrials) return true;
        }
        if (forced !== null) {
          grid[cell] = forced;
          if (!this.propagate(grid, [r, h + c])) return false;
          progress = true;
        }
      }
    }
    return true;
  }

  solve(): Int8Array {
    const { w, h } = this;
    const maxSide = Math.max(w, h);
    // Anggaran kerja deterministik per tier (node budget + trial probing).
    // Tier besar: probing sel-tunggal terbukti vakum (garis min 300rb+
    // penempatan, probing hanya memaksa 1-2 sel) — diberi jatah token saja
    // supaya tidak menghabiskan wall 60 dtk (timeout = skor NOL semua).
    const tier = maxSide <= 30 ? 'small' : maxSide <= 50 ? 'medium' : 'large';
    const budget = tier === 'small' ? 4000 : tier === 'medium' ? 3000 : 300;
    const firstBudget = tier === 'small' ? 4000 : tier === 'medium' ? 300 : 100;
    const probeTrials = tier === 'small' ? 6000 : tier === 'medium' ? 25000 : 1000;
    const maxRounds = tier === 'large' ? 1 : 3;
    const grid = this.grid;
    if (!this.propagateAll(grid)) return grid;
    if (this.isSolved(grid)) return grid;
    // Ronde 0: DFS dulu (percobaan DFS murni).
    this.budget = firstBudget;
    this.nodes = 0;
    let res = this.dfs(grid);
    if (res) return res;
    // Fallback probing saat DFS macet, lalu DFS lagi; ulangi per ronde.
    for (let round = 1; round <= maxRounds; round++) {
      if (!this.probe(grid, probeTrials)) return grid;
      if (this.isSolved(grid)) return grid;
      if (!this.propagateAll(grid)) return grid;
      this.budget = budget;
      this.nodes = 0;
      res = this.dfs(grid);
      if (res) return res;
    }
    return grid;
  }
}

function solvePuzzle(p: Puzzle): Int8Array {
  const solver = new Solver(p);
  return solver.solve();
}

function main(): void {
  const ids = readdirSync(INPUT).sort();
  for (const id of ids) {
    const text = readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8');
    const p = parsePuzzle(text);
    const grid = solvePuzzle(p);
    const lines: string[] = [];
    for (let r = 0; r < p.height; r++) {
      let row = '';
      for (let c = 0; c < p.width; c++) {
        row += grid[r * p.width + c] === FILLED ? '#' : '.';
      }
      lines.push(row);
    }
    mkdirSync(join(OUTPUT, id), { recursive: true });
    writeFileSync(join(OUTPUT, id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();
