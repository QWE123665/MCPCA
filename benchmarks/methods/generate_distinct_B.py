#!/usr/bin/env python3
"""
Draws a sparse non-negative k x r loading matrix B (mask ~ Bernoulli(density)
times |N(0,1)| magnitudes, matching generate_ground_truth_fig2b's own B
construction) subject to two hard constraints, via rejection sampling:
  - no column is all-zero (every component active somewhere)
  - no two columns are collinear (pairwise, not full rank -- when r>k,
    full column rank r is structurally impossible, so pairwise is the
    right and only achievable notion of "distinct")

Also provides required_density(k, r, eps), a cheap closed-form starting
point (max(0.2, 1-(eps/r)**(1/k))) that keeps the expected number of
all-zero columns below eps -- NOT a guarantee by itself (see the
conversation: collinearity specifically needs the explicit check below),
just a way to keep the rejection sampler's redraw rate low.
"""
import numpy as np


def required_density(k, r, eps=0.01):
    """Smallest density (floored at 0.2, the paper's own value) keeping
    E[number of all-zero columns] = r*(1-density)^k below eps."""
    base = 1 - (eps / r) ** (1 / k)
    return max(0.2, base)


def has_violation(B, tol=1e-9):
    if np.any(B.sum(axis=0) == 0):
        return True
    norms = np.linalg.norm(B, axis=0)
    Bn = B / norms
    cos = np.abs(Bn.T @ Bn)
    np.fill_diagonal(cos, 0)
    return bool(np.any(cos > 1 - tol))


def draw_distinct_B(k, r, rng, density=None, eps=0.01, max_tries=2000):
    """Returns (B, n_tries, density_used). Raises RuntimeError if no valid
    draw is found within max_tries (a sign density is too low for this
    (k, r), not just unlucky)."""
    if density is None:
        density = required_density(k, r, eps)
    for attempt in range(1, max_tries + 1):
        mask = rng.random((k, r)) < density
        B = mask * np.abs(rng.standard_normal((k, r)))
        if not has_violation(B):
            return B, attempt, density
    raise RuntimeError(
        f"no valid B (no empty/collinear columns) after {max_tries} tries "
        f"at k={k}, r={r}, density={density:.3f} -- density is too low for this (k,r)"
    )


if __name__ == "__main__":
    # Smoke test across the existing p/k/r sweep's actual (k, r) pairs.
    rng = np.random.default_rng(0)
    POINTS = [
        # (label, k, r)
        ("p-sweep (k=50,r=60 fixed)", 50, 60),
        ("r-sweep worst (k=50,r=100)", 50, 100),
        ("k-sweep k=10,r=60", 10, 60),
        ("k-sweep k=20,r=60", 20, 60),
        ("k-sweep k=35,r=60", 35, 60),
        ("k-sweep k=75,r=60", 75, 60),
        ("k-sweep k=800,r=60", 800, 60),
    ]
    for label, k, r in POINTS:
        d = required_density(k, r)
        tries_list = []
        for trial in range(20):
            B, n_tries, density_used = draw_distinct_B(k, r, rng, density=d)
            tries_list.append(n_tries)
        print(f"{label}: density={d:.3f}, tries over 20 draws: "
              f"mean={np.mean(tries_list):.2f} max={max(tries_list)}")
