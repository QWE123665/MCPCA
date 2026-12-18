#!/usr/bin/env python3
"""
General-purpose rank-selection tool: given ANY tensor (p x p x k covariance
stack) and a rank range, computes the project's three rank-selection
criteria and writes out (1) a JSON of the raw per-pair results and (2) a
single self-contained HTML page with one slider -- the combined score
(min of the three criteria, graded against one shared threshold) vs. rank.

Criteria (as described in the paper's supplementary information):
  1. init-consistency(r): decompose at rank r from N_SEEDS different seeds,
     greedy-match every pair of A's, average per-pair similarity.
  2. persistence(r -> r+gap): for each seed, decompose at r and at r+gap
     (same seed), greedy-match r's components into the r+gap set.
  3. bootstrap-consistency(r): decompose a resampled version of T at a
     fixed seed, compare back to the non-resampled baseline. TWO modes:
       - real resampling, if you pass --raw-data/--raw-groups (per-sample
         data + a group/context label per sample, matching this project's
         usual convention) -- resamples SAMPLES within each context and
         rebuilds T from scratch, exactly like the dataset-specific scripts.
       - Wishart fallback, if you only have the tensor itself (no raw
         per-sample data): T_boot[:,:,i] ~ Wishart(T[:,:,i], n_i) / n_i,
         a parametric bootstrap of the covariance matrix that only needs
         each context's effective sample size n_i (--context-sizes, or a
         single shared value via --n-per-context; defaults to 10*p if
         neither is given, with a clear warning -- this is a real
         approximation, not a substitute for actual resampling, and is
         only as good as the Gaussianity of that assumption).

Reuses computations: every (rank, seed) decomposition is cached in memory
(and optionally on disk via --cache-dir) keyed by (rank, key), so init's
decompositions at a given rank are reused by persistence's r-1*gap targets
whenever they land on the same (rank, seed) pair, and reruns of this script
against the same tensor/cache-dir skip already-computed points entirely.

Usage (as part of the mcpca package -- run with -m so relative imports work):
  python3 -m mcpca.rank_selection <tensor.npy> <rank_min> <rank_max> \\
      [--step 1] [--seeds 10] [--boot 10] [--gap 5] [--threshold 0.9] \\
      [--n-per-context N | --context-sizes n1,n2,...] \\
      [--raw-data raw.npy --raw-groups groups.npy] \\
      [--cache-dir DIR] [--out out.json] [--html [out.html]]

(PYTHONPATH must include this repo's src/ directory, as for any other
mcpca usage, unless the package is installed.)
"""
import os
import sys
import argparse
import itertools
import json
import tempfile
import webbrowser
from pathlib import Path

import numpy as np

from time import time

from ._spm import spm_21sym, partial_svd, _fmt_hms
from .MCPCA_core import similarity_measures


class DecompCache:
    """In-memory + optional disk cache of A matrices, keyed by (rank, key).
    key is a seed (int) or a string like 'fixed' or 'boot3'. Shared across
    init-consistency and persistence so overlapping (rank, seed) pairs are
    only ever decomposed once."""

    def __init__(self, cache_dir=None, tag="tensor"):
        self.mem = {}
        self.on_new = None  # called once per (rank, key) the first time it is needed
        self.cache_dir = cache_dir
        self.tag = tag
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

    def _disk_path(self, rank, key):
        # "_rng": decompositions seeded with their own generator (spm_21sym random_state)
        return os.path.join(self.cache_dir, f"{self.tag}_r{rank}_{key}_rng.npy")

    def get_or_compute(self, rank, key, compute_fn):
        mk = (rank, key)
        if mk in self.mem:
            return self.mem[mk]
        if self.on_new is not None:
            self.on_new()
        if self.cache_dir:
            p = self._disk_path(rank, key)
            if os.path.exists(p):
                A = np.load(p)
                self.mem[mk] = A
                return A
        A = compute_fn()
        self.mem[mk] = A
        if self.cache_dir:
            np.save(self._disk_path(rank, key), A)
        return A


class _Progress:
    """Progress bar on stderr in the same style as spm_21sym's verbose bar.

    On a terminal it redraws in place after every tick; otherwise (e.g. a SLURM
    log file) it prints one bar line per `write` call, so logs stay readable."""

    def __init__(self, total):
        self.total, self.done, self.label = max(total, 1), 0, ""
        self.t_start = time()
        self.tty = sys.stderr.isatty()

    def _line(self):
        elapsed = time() - self.t_start
        remaining = elapsed / self.done * (self.total - self.done) if self.done else 0
        filled = int(20 * self.done / self.total)
        bar = '█' * filled + ' ' * (20 - filled)
        return (f"{int(100 * self.done / self.total):3d}%|{bar}| {self.done}/{self.total} decompositions "
                f"[{_fmt_hms(elapsed)}<{_fmt_hms(remaining)}] {self.label}")

    def update(self):
        self.done += 1
        if self.tty:
            print("\r" + self._line(), end="", file=sys.stderr, flush=True)

    def write(self, msg):
        if self.tty:
            print("\r\033[K" + msg, flush=True)
            print(self._line(), end="", file=sys.stderr, flush=True)
        else:
            print(msg, flush=True)
            print(self._line(), file=sys.stderr, flush=True)

    def close(self):
        if self.tty:
            print("\r\033[K", end="", file=sys.stderr, flush=True)


def frac_above(values, threshold):
    values = np.asarray(values)
    return float((values > threshold).mean())


def robustness_scores(results, threshold, exponent=3):
    """Robustness score per rank from run_rank_selection's results.

    For each criterion c (init, persist, and boot when computed),
    S_c(r) = mean_j [min(a_cj(r) / threshold, 1)] ** exponent over its Ascores a_cj(r);
    the robustness score is S(r) = min_c S_c(r). Returns {rank: score}.
    """
    scores = {}
    for row in results:
        crit = [row[c] for c in ("init", "persist", "boot") if row.get(c) is not None]
        scores[row["r"]] = min(float(np.mean(np.minimum(np.asarray(a) / threshold, 1.0) ** exponent))
                               for a in crit)
    return scores


def run_rank_selection(T, rank_min, rank_max, step=1, seeds=10, boot=10, gap=5,
                        threshold=0.9, fixed_seed=18, n_per_context=None, context_sizes=None,
                        raw_data=None, raw_groups=None, boot_tensors=None, cache_dir=None, tag="tensor",
                        out=None, html=False, verbose=True):
    """Programmatic entry point -- same computation as the CLI, callable
    directly with an in-memory tensor (no file paths needed for T itself).

    T: (p, p, k) covariance-stack ndarray.
    raw_data, raw_groups: optional in-memory arrays (not paths) for real
      bootstrap resampling -- raw_data is (n_samples, p), raw_groups is
      (n_samples,) of context labels aligned with raw_data.
    boot_tensors: optional list of (p, p, k) bootstrap tensors built by the caller, for
      resampling schemes other than samples-within-context (e.g. resampling whole
      documents). Takes precedence over raw_data/raw_groups and the Wishart fallback.
    n_per_context, context_sizes: optional Wishart-fallback sample sizes
      (int, or a (k,) array/list) if raw_data/raw_groups aren't available.
      If none of these four are given, bootstrap-consistency is skipped.
    out: optional path to also write the JSON results.
    html: False (default) for no page; True to write the interactive page (combined score vs
      rank with a threshold slider) next to `out` (or to a temporary file if `out` is not given)
      and open it in the default browser; or a path to write the page there and open it.
      The browser is not opened inside a SLURM job or on Linux without a display.
    verbose: print progress messages and a progress bar over the decompositions
      (one tick per decomposition; cached ones tick instantly).

    Returns the list of per-rank result dicts (same shape written to `out`).
    """
    def log(*a, **kw):
        if verbose:
            print(*a, **kw, flush=True)

    p, _, k = T.shape
    log(f"loaded tensor: {T.shape}")

    ranks = list(range(rank_min, rank_max + 1, step))
    needed_ranks = sorted(set(ranks) | {r + gap for r in ranks})
    r_max = max(needed_ranks)

    cache = DecompCache(cache_dir, tag)

    T_mat = T.reshape(p, -1)
    svd_base = partial_svd(T_mat, r_max)

    def decompose(T_arg, precomputed_svd, rank, key):
        def compute():
            seed = key if isinstance(key, int) else fixed_seed
            A, _ = spm_21sym(T_arg, rank, precomputed_svd=precomputed_svd, random_state=seed)
            return A
        return cache.get_or_compute(rank, key, compute)

    # --- bootstrap tensors: real resampling if raw data given, else Wishart fallback ---
    given_boot = boot_tensors
    boot_tensors = []
    if given_boot is not None:
        log(f"using {len(given_boot)} bootstrap tensors given by the caller...")
        for b, T_boot in enumerate(given_boot):
            assert T_boot.shape == T.shape, f"boot tensor {b} has shape {T_boot.shape}, expected {T.shape}"
            boot_tensors.append((T_boot, partial_svd(T_boot.reshape(p, -1), r_max)))
    elif raw_data is not None and raw_groups is not None:
        log("building bootstrap tensors via REAL resampling of raw data...")
        context_labels = sorted(set(raw_groups))
        assert len(context_labels) == k, \
            f"raw_groups implies {len(context_labels)} contexts, tensor has k={k}"
        group_idx = {g: np.where(raw_groups == g)[0] for g in context_labels}
        rng = np.random.default_rng(0)
        for b in range(boot):
            covs = []
            for g in context_labels:
                idx = group_idx[g]
                bidx = rng.choice(idx, size=len(idx), replace=True)
                covs.append(np.cov(raw_data[bidx], rowvar=False))
            T_boot = np.stack(covs, axis=2)
            T_boot_mat = T_boot.reshape(p, -1)
            boot_tensors.append((T_boot, partial_svd(T_boot_mat, r_max)))
            log(f"  boot tensor {b} built (real resample)")
    elif context_sizes is not None or n_per_context is not None:
        if context_sizes is not None:
            n_i = np.array([int(x) for x in context_sizes]) if not isinstance(context_sizes, str) \
                else np.array([int(x) for x in context_sizes.split(",")])
            assert len(n_i) == k, f"context_sizes has {len(n_i)} values, tensor has k={k}"
        else:
            n_i = np.full(k, n_per_context)
        log("building bootstrap tensors via Wishart parametric fallback...")
        rng = np.random.default_rng(0)
        for b in range(boot):
            covs = []
            for i in range(k):
                n = int(n_i[i])
                Sigma = T[:, :, i]
                # sample a Wishart(Sigma, n)/n draw: Z ~ N(0, Sigma), n draws, sample cov
                L = np.linalg.cholesky(Sigma + 1e-9 * np.eye(p))
                Z = rng.standard_normal((n, p)) @ L.T
                covs.append(np.cov(Z, rowvar=False))
            T_boot = np.stack(covs, axis=2)
            T_boot_mat = T_boot.reshape(p, -1)
            boot_tensors.append((T_boot, partial_svd(T_boot_mat, r_max)))
            log(f"  boot tensor {b} built (Wishart)")
    else:
        log("no raw_data/raw_groups or context_sizes/n_per_context given -- skipping "
            "bootstrap-consistency entirely (combined score will be min(init, persist) only).")

    # --- main sweep ---
    seed_list = list(range(seeds))
    n_decomp = len(seed_list) * len(needed_ranks) + (len(ranks) * (1 + len(boot_tensors)) if boot_tensors else 0)
    bar = _Progress(n_decomp) if verbose else None
    if bar is not None:
        cache.on_new = bar.update
        log = lambda *a, **kw: bar.write(" ".join(str(x) for x in a))
    results = []
    for r in ranks:
        row = {"r": r}
        if bar is not None:
            bar.label = f"(rank {r})"

        A_by_seed = {s: decompose(T, svd_base, r, s) for s in seed_list}
        init_pairs = [similarity_measures(A_by_seed[s1], A_by_seed[s2])[0]
                      for s1, s2 in itertools.combinations(seed_list, 2)]
        row["init"] = init_pairs
        row["init_mean"] = float(np.mean(init_pairs))
        row["init_frac_gt"] = frac_above(init_pairs, threshold)

        target = r + gap
        A_target_by_seed = {s: decompose(T, svd_base, target, s) for s in seed_list}
        persist_pairs = [similarity_measures(A_by_seed[s], A_target_by_seed[s])[0] for s in seed_list]
        row["persist"] = persist_pairs
        row["persist_mean"] = float(np.mean(persist_pairs))
        row["persist_frac_gt"] = frac_above(persist_pairs, threshold)

        if boot_tensors:
            A_fixed = decompose(T, svd_base, r, "fixed")
            boot_pairs = []
            for b, (T_boot, svd_boot) in enumerate(boot_tensors):
                def compute_boot():
                    A, _ = spm_21sym(T_boot, r, precomputed_svd=svd_boot, random_state=fixed_seed)
                    return A
                A_boot = cache.get_or_compute(r, f"boot{b}", compute_boot)
                boot_pairs.append(similarity_measures(A_fixed, A_boot)[0])
            row["boot"] = boot_pairs
            row["boot_mean"] = float(np.mean(boot_pairs))
            row["boot_frac_gt"] = frac_above(boot_pairs, threshold)
        else:
            row["boot"] = None
            row["boot_mean"] = None
            row["boot_frac_gt"] = None

        results.append(row)
        boot_str = f"{row['boot_mean']:.4f}" if row["boot_mean"] is not None else "skipped"
        log(f"r={r:3d}  init={row['init_mean']:.4f}  persist={row['persist_mean']:.4f}  boot={boot_str}")

    if bar is not None:
        bar.close()
        cache.on_new = None
        log = lambda *a, **kw: print(*a, **kw, flush=True)

    if out:
        with open(out, "w") as f:
            json.dump(results, f, indent=2)
        log(f"wrote {out}")

    if html:
        if html is True:
            html = Path(out).with_suffix(".html") if out else None
        path = write_html(results, html, threshold, gap)
        log(f"wrote {path}")
        if _can_open_browser():
            webbrowser.open(Path(path).resolve().as_uri())

    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tensor_path")
    ap.add_argument("rank_min", type=int)
    ap.add_argument("rank_max", type=int)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=10, help="number of seeds for init-consistency / persistence")
    ap.add_argument("--boot", type=int, default=10, help="number of bootstrap resamples")
    ap.add_argument("--gap", type=int, default=5, help="persistence gap, r -> r+gap")
    ap.add_argument("--threshold", type=float, default=0.9, help="default slider position in the HTML")
    ap.add_argument("--fixed-seed", type=int, default=18, help="seed used for the bootstrap-consistency baseline")
    ap.add_argument("--n-per-context", type=int, default=None,
                     help="single shared effective sample size per context, for the Wishart bootstrap fallback")
    ap.add_argument("--context-sizes", type=str, default=None,
                     help="comma-separated per-context effective sample sizes (length k), for the Wishart fallback")
    ap.add_argument("--raw-data", type=str, default=None,
                     help="path to a (n_samples, p) array -- enables REAL bootstrap resampling instead of the Wishart fallback")
    ap.add_argument("--raw-groups", type=str, default=None,
                     help="path to a (n_samples,) array of context labels, aligned with --raw-data")
    ap.add_argument("--cache-dir", type=str, default=None, help="disk cache dir for decomposed A matrices (reused across reruns)")
    ap.add_argument("--tag", type=str, default="tensor", help="cache key prefix, so different tensors' caches don't collide")
    ap.add_argument("--out", type=str, default="rank_selection_results.json")
    ap.add_argument("--html", nargs="?", const=True, default=False, metavar="PATH",
                    help="open the interactive page in a browser; give PATH to also keep it there")
    args = ap.parse_args()

    T_base = np.load(args.tensor_path)
    raw_data = np.load(args.raw_data) if args.raw_data else None
    raw_groups = np.load(args.raw_groups, allow_pickle=True) if args.raw_groups else None

    run_rank_selection(
        T_base, args.rank_min, args.rank_max, step=args.step, seeds=args.seeds, boot=args.boot,
        gap=args.gap, threshold=args.threshold, fixed_seed=args.fixed_seed,
        n_per_context=args.n_per_context, context_sizes=args.context_sizes,
        raw_data=raw_data, raw_groups=raw_groups,
        cache_dir=args.cache_dir, tag=args.tag, out=args.out, html=args.html,
    )


HTML_TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Rank Selection -- Combined Score</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #fcfcfb; color: #0b0b0b; margin: 0; padding: 32px 24px 56px; }}
  .wrap {{ max-width: 780px; margin: 0 auto; }}
  h1 {{ font-size: 19px; font-weight: 650; margin: 0 0 6px; }}
  .sub {{ font-size: 12.5px; color: #52514e; line-height: 1.5; margin: 0 0 20px; }}
  .panel {{ background: #f2f1ed; border: 1px solid #e2e0d9; border-radius: 10px; padding: 14px 18px; margin-bottom: 16px; }}
  .panel-label {{ font-size: 12.5px; margin: 0 0 8px; }}
  .panel-label b {{ font-weight: 650; }}
  input[type=range] {{ width: 100%; height: 4px; -webkit-appearance: none; appearance: none; background: #e2e0d9; border-radius: 2px; outline: none; margin: 2px 0; }}
  input[type=range]::-webkit-slider-thumb {{ -webkit-appearance: none; appearance: none; width: 15px; height: 15px; border-radius: 50%; background: #c0392b; cursor: pointer; border: 2px solid #fcfcfb; box-shadow: 0 0 0 1px #c0392b; }}
  svg {{ display: block; width: 100%; height: auto; }}
  .tick {{ fill: #83817a; font-size: 9.5px; }}
  .axis-title {{ fill: #52514e; font-size: 10.5px; font-weight: 600; }}
</style></head>
<body><div class="wrap">
  <h1>Rank Selection -- Combined Score</h1>
  <p class="sub">
    Combined score = min of the criteria's graded pass scores (init-consistency, persistence at
    gap={gap}, and bootstrap-consistency if computed), each scored as
    <code>mean(min(v/threshold, 1)^3)</code> against the slider's shared threshold. If no bootstrap
    was computed (no raw data or context sizes given), the combined score is min(init, persist) only.
  </p>
  <div class="panel">
    <p class="panel-label">threshold = <b id="thresh-label">{threshold:.2f}</b></p>
    <input type="range" id="thresh-slider" min="0.05" max="1" step="0.01" value="{threshold}"/>
  </div>
  <div id="chart"></div>
</div>
<script>
const DATA = {data_json};
const SCORE_EXP = 3;

function ratioScore(values, threshold) {{
  return values.reduce((a, v) => a + Math.pow(Math.min(v / threshold, 1), SCORE_EXP), 0) / values.length;
}}

function combinedScore(row, threshold) {{
  const scores = [ratioScore(row.init, threshold), ratioScore(row.persist, threshold)];
  if (row.boot) scores.push(ratioScore(row.boot, threshold));
  return Math.min(...scores);
}}

function draw(threshold) {{
  const ranks = DATA.map(d => d.r);
  const scores = DATA.map(d => combinedScore(d, threshold));

  const W = 720, H = 300, M = {{l: 40, r: 16, t: 10, b: 30}};
  const iw = W - M.l - M.r, ih = H - M.t - M.b;
  const rMin = Math.min(...ranks), rMax = Math.max(...ranks);
  const sx = r => M.l + (r - rMin) / (rMax - rMin || 1) * iw;
  const sy = v => M.t + (1 - v) * ih;

  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}">`;
  [0, 0.5, 1.0].forEach(v => {{
    svg += `<line x1="${{M.l}}" y1="${{sy(v)}}" x2="${{M.l+iw}}" y2="${{sy(v)}}" stroke="#e2e0d9"/>`;
    svg += `<text class="tick" x="${{M.l-4}}" y="${{sy(v)+3}}" text-anchor="end">${{v.toFixed(1)}}</text>`;
  }});
  const xStep = ranks.length > 15 ? Math.ceil(ranks.length / 10) : 1;
  ranks.forEach((r, i) => {{
    if (i % xStep === 0) svg += `<text class="tick" x="${{sx(r)}}" y="${{M.t+ih+11}}" text-anchor="middle">${{r}}</text>`;
  }});
  const path = ranks.map((r, i) => `${{i===0?'M':'L'}}${{sx(r).toFixed(1)}},${{sy(scores[i]).toFixed(1)}}`).join(' ');
  svg += `<path d="${{path}}" fill="none" stroke="#c0392b" stroke-width="2"/>`;
  ranks.forEach((r, i) => svg += `<circle cx="${{sx(r).toFixed(1)}}" cy="${{sy(scores[i]).toFixed(1)}}" r="2.5" fill="#c0392b"/>`);
  svg += `<text class="axis-title" x="${{M.l+iw/2}}" y="${{H-2}}" text-anchor="middle">rank</text>`;
  svg += `<text class="axis-title" transform="translate(12,${{M.t+ih/2}}) rotate(-90)" text-anchor="middle">combined score</text>`;
  svg += `</svg>`;
  document.getElementById('chart').innerHTML = svg;
}}

const slider = document.getElementById('thresh-slider');
const label = document.getElementById('thresh-label');
slider.addEventListener('input', () => {{
  const t = parseFloat(slider.value);
  label.textContent = t.toFixed(2);
  draw(t);
}});
draw(parseFloat(slider.value));
</script>
</body></html>
"""


def _can_open_browser():
    """False inside a SLURM job or on Linux without a display, where webbrowser could block."""
    if "SLURM_JOB_ID" in os.environ:
        return False
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    return True


def write_html(results, path, threshold, gap):
    """Write the interactive page to `path` (a temporary file if None); returns the path."""
    if path is None:
        fd, path = tempfile.mkstemp(prefix="mcpca_rank_selection_", suffix=".html")
        os.close(fd)
    html = HTML_TEMPLATE.format(data_json=json.dumps(results), threshold=threshold, gap=gap)
    with open(path, "w") as f:
        f.write(html)
    return path


if __name__ == "__main__":
    main()
