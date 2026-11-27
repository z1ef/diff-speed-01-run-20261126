// Fast line diff: a drop-in that answers exactly like makefun-diff 1.0.0, faster.
//
// The patch format and the edit-script rule are fixed by the competition:
// lines are cut after every "\n", the common prefix and suffix of lines are kept,
// and between them Myers's greedy search picks, on each diagonal, the path that
// reaches furthest into the old text, preferring a deletion on a tie, never
// stepping past either text's end, and following every run of equal lines as far
// as it goes. The patch then groups change runs into hunks with 3 kept lines of
// context on each side, merging runs at most 6 kept lines apart.
//
// This module implements that same rule, but organised for speed:
//   1. Lines are interned to small integer ids (one shared table per call), so
//      line equality is a single integer compare instead of a string compare,
//      and repeated lines (blank lines, braces, boilerplate) are stored once.
//   2. The greedy search keeps its furthest-reach table as flat Int32Array
//      layers (layer d starts at index d*d), one integer per (d, k), instead of
//      a heap object per path. The layers are then walked backwards to recover
//      the exact same edit script the forward search chose, move by move.
//   3. The patch is rendered from the recovered runs in one pass.
//
// Nothing is cached between calls: each run(input) answers its case alone.

const KEEP = 0;
const DELETE = 1;
const INSERT = 2;

/** The patch's first word, and the kept lines a hunk shows around each run. */
const FORMAT = 'makefun-diff/1';
const CONTEXT = 3;

/**
 * Split a text into lines (each keeping its "\n", except a last line without
 * one) and intern each line to an integer id. The table is shared by both texts
 * of one call, so equal lines in old and new get the same id. Returns the ids
 * and appends new strings to `lines`.
 */
function tokenize(text, map, lines) {
  const parts = text.split('\n');
  const last = parts.length - 1;
  const ids = new Int32Array(parts.length);
  let n = 0;
  for (let i = 0; i < last; i++) {
    const s = parts[i] + '\n';
    let id = map.get(s);
    if (id === undefined) {
      id = lines.length;
      map.set(s, id);
      lines.push(s);
    }
    ids[n++] = id;
  }
  if (parts[last] !== '') {
    const s = parts[last];
    let id = map.get(s);
    if (id === undefined) {
      id = lines.length;
      map.set(s, id);
      lines.push(s);
    }
    ids[n++] = id;
  }
  return ids.subarray(0, n);
}

/**
 * The edit script between two id arrays as runs [{ kind, count }] in order,
 * following the greedy rule exactly: for d = 0, 1, ... and each diagonal
 * k = x - y from -d to d in steps of 2, the furthest point a path of d edits
 * reaches on k comes from diagonal k - 1 by a deletion or from k + 1 by an
 * insertion, whichever reaches further into the old text (the deletion on a
 * tie); a move past the end of either text is no candidate; from there the
 * path follows equal lines as far as they go. The first path to reach both
 * ends is the script.
 *
 * The forward pass stores one furthest-x layer per d in a single flat array
 * (layer d at [d*d, (d+1)*d), index d*d + (k + d)); -1 marks a diagonal no
 * path reached. The backward pass re-derives each step's move from those
 * layers, so the recovered script is the one the forward pass chose.
 *
 * The table is one module-level buffer, reused across calls and grown as
 * needed, never shrunk: a case's search is the run's hot loop, and rebuilding
 * a tens-of-megabytes table per case would cost more than the search. It is
 * safe to reuse because every slot the search reads was written earlier in
 * the same call: the forward loop writes every slot of each layer it
 * completes (a furthest x, or -1 where no path reached), and only slots of
 * completed layers are ever read.
 */
let V = new Int32Array(1 << 24);

function editRuns(a, b) {
  const N = a.length;
  const M = b.length;
  const maxEdit = N + M;

  // Local alias of the shared table, so the hot loop reads a plain local.
  // Grow it when layer d needs more than it holds; the module-level copy
  // keeps the grown buffer for the next call.
  let v = V;
  const ensure = (d) => {
    const need = (d + 1) * (d + 1);
    if (need > v.length) {
      let cap = v.length;
      while (cap < need) cap *= 2;
      const grown = new Int32Array(cap);
      grown.set(v.subarray(0, d * d));
      v = grown;
      V = grown;
    }
  };

  let foundD = -1;
  let foundK = 0;
  outer: for (let d = 0; d <= maxEdit; d++) {
    ensure(d);
    const base = d * d;
    if (d === 0) {
      let x = 0;
      let y = 0;
      while (x < N && y < M && a[x] === b[y]) { x++; y++; }
      v[base] = x;
      if (x >= N && y >= M) { foundD = 0; foundK = 0; break; }
      continue;
    }
    const prev = (d - 1) * (d - 1);
    // Running indices into the previous layer and this one: each step of k
    // by 2 moves each index by 2.
    let i1 = prev - 2; // v[d-1][k-1] for k = -d
    let i2 = prev;     // v[d-1][k+1] for k = -d
    let iw = base;     // v[d][k] for k = -d
    for (let k = -d; k <= d; k += 2, i1 += 2, i2 += 2, iw += 2) {
      // Furthest x reached on the two diagonals this step extends from (-1
      // when the diagonal is out of range or no path reached it).
      const x1 = k > -d ? v[i1] : -1; // diagonal k - 1
      const x2 = k < d ? v[i2] : -1;  // diagonal k + 1
      // A deletion consumes old line x1 (valid while x1 < N); an insertion
      // consumes new line x2 - k - 1 (valid while x2 - k <= M).
      const canRemove = x1 >= 0 && x1 < N;
      const canAdd = x2 >= 0 && x2 - k <= M;
      let x;
      if (canRemove && (!canAdd || x1 + 1 >= x2)) {
        x = x1 + 1; // deletion: further into the old text, or tied
      } else if (canAdd) {
        x = x2; // insertion
      } else {
        v[iw] = -1;
        continue;
      }
      let y = x - k;
      while (x < N && y < M && a[x] === b[y]) { x++; y++; }
      v[iw] = x;
      if (x >= N && y >= M) { foundD = d; foundK = k; break outer; }
    }
  }
  if (foundD < 0) throw new Error('diff: the search ended without reaching both ends');

  // Walk the layers backwards, re-deriving each step's move the same way the
  // forward pass chose it, and collect the runs in reverse order.
  const rev = [];
  let d = foundD;
  let k = foundK;
  let x = v[d * d + k + d];
  while (d > 0) {
    const prev = (d - 1) * (d - 1);
    const x1 = k > -d ? v[prev + k + d - 2] : -1;
    const x2 = k < d ? v[prev + k + d] : -1;
    const canRemove = x1 >= 0 && x1 < N;
    const canAdd = x2 >= 0 && x2 - k <= M;
    let kind;
    let prevK;
    let prevX;
    let moveX;
    if (canRemove && (!canAdd || x1 + 1 >= x2)) {
      kind = DELETE; prevK = k - 1; prevX = x1; moveX = x1 + 1;
    } else {
      kind = INSERT; prevK = k + 1; prevX = x2; moveX = x2;
    }
    const snake = x - moveX;
    if (snake > 0) rev.push({ kind: KEEP, count: snake });
    rev.push({ kind, count: 1 });
    x = prevX;
    k = prevK;
    d--;
  }
  if (x > 0) rev.push({ kind: KEEP, count: x }); // the opening run of equals

  // Reverse once, merging runs of the same kind that sit next to each other.
  const runs = [];
  for (let i = rev.length - 1; i >= 0; i--) {
    const r = rev[i];
    const last = runs[runs.length - 1];
    if (last !== undefined && last.kind === r.kind) last.count += r.count;
    else runs.push({ kind: r.kind, count: r.count });
  }
  return runs;
}

/** A line as the patch writes it: its op, the line, and "%" on a line of its own when it had no newline. */
function written(op, line) {
  return line.charCodeAt(line.length - 1) === 10 ? op + line : op + line + '\n%\n';
}

/** The patch of input.old into input.new, as one string. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('diff: the input is { old, new }, two strings');
  }
  const map = new Map();
  const lines = [];
  const a = tokenize(input.old, map, lines);
  const b = tokenize(input.new, map, lines);
  const n = a.length;
  const m = b.length;

  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && a[prefix] === b[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && a[n - 1 - suffix] === b[m - 1 - suffix]) suffix++;

  const runs = [];
  if (prefix > 0) runs.push({ kind: KEEP, count: prefix });
  // A copy, not a view, so the search indexes a base array.
  runs.push(...editRuns(a.slice(prefix, n - suffix), b.slice(prefix, m - suffix)));
  if (suffix > 0) runs.push({ kind: KEEP, count: suffix });

  // The change runs: each a stretch of deletions and insertions between two
  // kept lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const r of runs) {
    if (r.kind === KEEP) {
      o += r.count;
      p += r.count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (r.kind === DELETE) {
      c.dels += r.count;
      o += r.count;
      deleted += r.count;
    } else {
      c.ins += r.count;
      p += r.count;
      inserted += r.count;
    }
  }

  // The hunks: change runs at most 2 * CONTEXT kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }

  const out = [`${FORMAT} old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) out.push(written('=', lines[a[at]]));
      for (let i = 0; i < c.dels; i++) out.push(written('-', lines[a[c.o + i]]));
      for (let i = 0; i < c.ins; i++) out.push(written('+', lines[b[c.p + i]]));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(written('=', lines[a[at]]));
  }
  return out.join('');
}
