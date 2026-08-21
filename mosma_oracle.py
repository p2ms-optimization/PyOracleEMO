"""
mosma3.py
=========================================================================
MOSMA-III : Modified Multi-Objective Slime Mould Algorithm with
            Reference-Direction (NSGA-III style) environmental selection.

A general-purpose, callable multi-objective optimizer: give it your own
objective function, variable bounds, and number of objectives, and it
returns an approximation of the Pareto front.

-------------------------------------------------------------------------
Quick start
-------------------------------------------------------------------------
    import numpy as np
    from mosma3 import mosma3

    def dtlz2(X, n_obj=3):
        ...  # vectorised objective function, X: (N, D) -> (N, n_obj)

    result = mosma3(dtlz2, dim=12, n_obj=3, lb=0.0, ub=1.0, seed=42)
    pareto_F = result.pareto_F      # objective values of the ND front
    pareto_X = result.pareto_X      # decision vectors of the ND front
-------------------------------------------------------------------------
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

ArrayLike = Union[float, Sequence[float], np.ndarray]
ObjFun = Callable[[np.ndarray], np.ndarray]


# =========================================================================
# 1. Reference-direction generation (Das & Dennis / "combn_sum")
# =========================================================================
def generate_reference_points(n_obj: int, H: int) -> np.ndarray:
    """Das-Dennis systematic reference points on the unit simplex.

    Returns an array of shape (R, n_obj) whose rows sum to 1.
    """

    def combn_sum(m: int, h: int) -> np.ndarray:
        if m == 1:
            return np.array([[h]], dtype=float)
        rows = []
        for i in range(h + 1):
            w = combn_sum(m - 1, h - i)
            rows.append(np.hstack([np.full((w.shape[0], 1), i), w]))
        return np.vstack(rows)

    return combn_sum(n_obj, H) / H


# =========================================================================
# 2. Non-dominated sorting
# =========================================================================
def fast_non_dominated_sort(Obj: np.ndarray) -> Tuple[np.ndarray, List[List[int]]]:
    """Standard fast non-dominated sort (minimisation).

    Returns:
        rank   : (N,) int array, rank[i] = 1 for the first (best) front
        fronts : list of lists of row-indices, one list per front
    """
    N = Obj.shape[0]
    rank = np.zeros(N, dtype=int)
    fronts: List[List[int]] = [[]]

    # domination matrix: dom[p, q] == True  <=>  p dominates q
    leq_all = np.all(Obj[:, None, :] <= Obj[None, :, :], axis=2)
    lt_any = np.any(Obj[:, None, :] < Obj[None, :, :], axis=2)
    dom = leq_all & lt_any
    np.fill_diagonal(dom, False)

    S: List[List[int]] = [list(np.flatnonzero(dom[p])) for p in range(N)]
    n = dom.sum(axis=0)  # n[q] = number of solutions dominating q

    fronts[0] = list(np.flatnonzero(n == 0))
    rank[fronts[0]] = 1
    n = n.copy()

    i = 0
    while fronts[i]:
        nxt: List[int] = []
        for p in fronts[i]:
            for q in S[p]:
                n[q] -= 1
                if n[q] == 0:
                    rank[q] = i + 2
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    fronts.pop()  # last appended front is always empty
    return rank, fronts


# =========================================================================
# 3. Reference-point association (perpendicular-distance NSGA-III style)
# =========================================================================
def associate_to_references(
    Obj: np.ndarray, Zref: np.ndarray, ideals: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """For every row of Obj (translated by the ideal point) finds the
    closest reference direction (perpendicular distance) in Zref.
    """
    Objt = Obj - ideals  # (N, M)
    W = Zref / np.linalg.norm(Zref, axis=1, keepdims=True)  # (R, M) unit dirs
    d1 = Objt @ W.T  # (N, R) projection length on each direction
    sq_norm = np.sum(Objt ** 2, axis=1, keepdims=True)  # (N, 1)
    d2_all = np.sqrt(np.maximum(sq_norm - d1 ** 2, 0.0))  # (N, R)
    pi_assoc = np.argmin(d2_all, axis=1)
    d2 = d2_all[np.arange(Obj.shape[0]), pi_assoc]
    return pi_assoc, d2


def normalize_objectives_01(Obj: np.ndarray) -> np.ndarray:
    """Min-max normalises each objective column to [0, 1]."""
    mn = Obj.min(axis=0)
    mx = Obj.max(axis=0)
    denom = mx - mn
    denom[denom <= np.finfo(float).eps] = 1.0
    return (Obj - mn) / denom


# =========================================================================
# 4. Environmental selection (elitist non-dominated sort + niching on Zref)
# =========================================================================
def environmental_selection_rd(
    Pop: np.ndarray, N: int, n_obj: int, dim: int, Zref: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Elitist non-dominated sort + reference-point niching selection.

    Pop: (P, dim + n_obj) matrix = [decision vars | objective values].
    Returns the next population of exactly N rows, same layout.
    """
    Obj = Pop[:, dim:dim + n_obj]
    _, fronts = fast_non_dominated_sort(Obj)

    selected: List[int] = []
    f_id = 0
    while f_id < len(fronts) and len(selected) + len(fronts[f_id]) <= N:
        selected.extend(fronts[f_id])
        f_id += 1

    if len(selected) == N:
        return Pop[selected, :]

    last_front = fronts[f_id]
    all_idx = selected + last_front
    ideals = Obj[all_idx, :].min(axis=0)

    pi_assoc, d2 = associate_to_references(Obj[all_idx, :], Zref, ideals)
    num_curr = len(selected)
    pi_curr = pi_assoc[:num_curr]
    pi_cand = pi_assoc[num_curr:]
    d2_cand = d2[num_curr:]

    rho = np.zeros(Zref.shape[0])
    for r in pi_curr:
        rho[r] += 1

    need = N - num_curr
    chosen_local: List[int] = []
    chosen_set = set()

    # safety guard against pathological infinite loops
    max_rounds = need * (len(last_front) + Zref.shape[0] + 10)
    rounds = 0

    while len(chosen_local) < need:
        rounds += 1
        if rounds > max_rounds:
            # fall back: fill remaining slots with best-by-distance candidates
            remaining = [j for j in range(len(last_front)) if j not in chosen_set]
            remaining.sort(key=lambda j: d2_cand[j])
            for j in remaining[: need - len(chosen_local)]:
                chosen_local.append(j)
                chosen_set.add(j)
            break

        min_rho = rho.min()
        sub_ref = np.flatnonzero(rho == min_rho)
        chosen_ref = sub_ref[rng.integers(0, len(sub_ref))]

        cand_idx_assigned = [j for j in range(len(pi_cand))
                              if pi_cand[j] == chosen_ref and j not in chosen_set]

        if cand_idx_assigned:
            if rho[chosen_ref] == 0:
                best_cand = min(cand_idx_assigned, key=lambda j: d2_cand[j])
            else:
                best_cand = cand_idx_assigned[rng.integers(0, len(cand_idx_assigned))]
            chosen_local.append(best_cand)
            chosen_set.add(best_cand)
            rho[chosen_ref] += 1
        else:
            rho[chosen_ref] = np.inf

    final_selected = selected + [last_front[j] for j in chosen_local]
    return Pop[final_selected, :]


# =========================================================================
# 5. Population initialisation strategies
# =========================================================================
def _random_init(N, dim, lb, ub, rng):
    return lb + rng.random((N, dim)) * (ub - lb)


def _scout_init(N, dim, n_obj, lb, ub, objfun, rng,
                 local_pop=20, local_iters=15, scout_std=0.1, spread_std=0.02):
    """Localized-scout seeding.

    For each objective m, runs a small local search (`local_pop` scouts,
    `local_iters` rounds) that greedily hill-climbs the m-th objective,
    then seeds a group of the main population around the best scout found.
    The remaining individuals are filled uniformly at random.
    """
    X = np.zeros((N, dim))
    num_groups = n_obj + 1
    group_size = N // num_groups

    for m_idx in range(n_obj):
        start = m_idx * group_size
        end = start + group_size

        scout_X = lb + rng.random((local_pop, dim)) * (ub - lb)
        best_scout_X = scout_X[0, :].copy()
        best_scout_score = np.inf

        for k in range(local_iters):
            scout_Obj = objfun(scout_X)
            min_idx = np.argmin(scout_Obj[:, m_idx])
            min_val = scout_Obj[min_idx, m_idx]
            if min_val < best_scout_score:
                best_scout_score = min_val
                best_scout_X = scout_X[min_idx, :].copy()

            explore = rng.random(local_pop) < 0.8
            noise = scout_std * rng.standard_normal((local_pop, dim)) * (ub - lb) * (1 - k / local_iters)
            hill_climb = best_scout_X + noise
            rand_reset = lb + rng.random((local_pop, dim)) * (ub - lb)
            scout_X = np.where(explore[:, None], hill_climb, rand_reset)
            scout_X = np.clip(scout_X, lb, ub)

        for i in range(start, end):
            if i == start:
                X[i, :] = best_scout_X
            else:
                X[i, :] = best_scout_X + spread_std * rng.standard_normal(dim) * (ub - lb)

    start_rand = n_obj * group_size
    remaining = N - start_rand
    X[start_rand:, :] = lb + rng.random((remaining, dim)) * (ub - lb)
    return np.clip(X, lb, ub)


def _sma_1obj(obj_m, dim, lb, ub, pop_size, max_iter, rng):
    """Single-objective Slime Mould Algorithm (Li et al., 2020).

    Minimises the scalar function `obj_m` (an (N, dim) -> (N,) callable).
    Used internally to auto-derive near-ideal decision vectors for each
    objective when the user does not supply `ideal_dec_func`.

    Returns
    -------
    X, fit : final population and fitness, sorted ascending (X[0] = best).
    """
    X = lb + rng.random((pop_size, dim)) * (ub - lb)
    fit = np.asarray(obj_m(X), dtype=float)
    order = np.argsort(fit)
    X, fit = X[order], fit[order]
    bestFitness = fit[0]
    BestX = X[0, :].copy()

    weight = np.ones((pop_size, dim))

    for it in range(1, max_iter + 1):
        worstFitness = fit[-1]
        S = bestFitness - worstFitness + np.finfo(float).eps

        r = rng.random(pop_size)
        ratio = (bestFitness - fit) / S + 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            log_ratio = np.log10(ratio)
        k = np.arange(pop_size)
        factor = np.where(k < pop_size / 2.0, 1 + r * log_ratio, 1 - r * log_ratio)
        weight[:, :] = factor[:, None]

        a = np.arctanh(np.clip(-(it / max_iter) + 1, -1 + 1e-12, 1 - 1e-12))
        b = 1 - it / max_iter

        reinit_mask = rng.random(pop_size) < 0.03
        p = np.tanh(np.abs(fit - bestFitness))
        vb = -a + 2 * a * rng.random((pop_size, dim))
        vc = -b + 2 * b * rng.random((pop_size, dim))
        A_idx = rng.integers(0, pop_size, size=pop_size)
        B_idx = rng.integers(0, pop_size, size=pop_size)
        use_vb = rng.random(pop_size) < p

        v = np.where(use_vb[:, None], vb, vc)
        newX = BestX + v * (weight * X[A_idx, :] - X[B_idx, :])
        rand_X = lb + rng.random((pop_size, dim)) * (ub - lb)
        SolX = np.where(reinit_mask[:, None], rand_X, newX)
        SolX = np.clip(SolX, lb, ub)

        SolFit = np.asarray(obj_m(SolX), dtype=float)

        combinedX = np.vstack([X, SolX])
        combinedFit = np.concatenate([fit, SolFit])
        order = np.argsort(combinedFit)[:pop_size]
        X, fit = combinedX[order], combinedFit[order]

        if fit[0] < bestFitness:
            bestFitness = fit[0]
            BestX = X[0, :].copy()

    return X, fit


def _auto_oracle_dec_func(objfun, dim, n_obj, lb, ub, rng, sma_pop=20, sma_iter=50):
    """Builds an `ideal_dec_func` automatically (no user-supplied oracle):
    runs single-objective SMA on each objective in turn and uses the
    resulting sorted sub-population as that objective's near-ideal points.
    """
    per_obj_X: List[np.ndarray] = []
    for m in range(n_obj):
        def obj_m(X, m=m):
            return np.asarray(objfun(X), dtype=float)[:, m]
        Xm, _ = _sma_1obj(obj_m, dim, lb, ub, sma_pop, sma_iter, rng)
        per_obj_X.append(Xm)

    def ideal_dec_func(group_size):
        rows = []
        for Xm in per_obj_X:
            if group_size <= Xm.shape[0]:
                rows.append(Xm[:group_size, :])
            else:
                reps = int(np.ceil(group_size / Xm.shape[0]))
                rows.append(np.tile(Xm, (reps, 1))[:group_size, :])
        return np.vstack(rows)

    return ideal_dec_func


def _oracle_init(N, dim, n_obj, lb, ub, ideal_dec_func, rng,
                  random_frac=None, noise_std=0.05):
    """Ideal-point ("Oracle") seeding: uses `ideal_dec_func` (user-supplied
    or auto-derived via SMA) to seed decision vectors near each objective's
    individual optimum, with Gaussian noise for diversity.

    random_frac : float in [0, 1], optional
        Fraction of the N individuals that are plain uniform-random. The
        remaining (1 - random_frac) individuals are split as evenly as
        possible across the n_obj objectives (each objective's share seeded
        around its oracle point(s), perturbed with Gaussian noise scaled to
        the search range). If None, defaults to 1/(n_obj + 1), reproducing
        the original equal-groups behaviour.
    """
    if random_frac is None:
        random_frac = 1.0 / (n_obj + 1)
    random_frac = float(np.clip(random_frac, 0.0, 1.0))

    X = np.zeros((N, dim))
    random_count = int(round(random_frac * N))
    random_count = min(random_count, N)
    oracle_count = N - random_count

    base = oracle_count // n_obj if n_obj > 0 else 0
    extra = oracle_count - base * n_obj
    group_sizes = [base + 1 if m < extra else base for m in range(n_obj)]

    max_group = max(group_sizes) if group_sizes else 0
    if max_group > 0:
        ideal_X = np.asarray(ideal_dec_func(max_group))
    else:
        ideal_X = np.zeros((0, dim))

    pos = 0
    for m, gsize in enumerate(group_sizes):
        if gsize == 0:
            continue
        block = ideal_X[m * max_group: m * max_group + gsize, :]
        for i in range(gsize):
            if i == 0:
                X[pos, :] = block[0, :]
            else:
                noise = noise_std * rng.standard_normal(dim) * (ub - lb)
                X[pos, :] = block[i % block.shape[0], :] + noise
            pos += 1

    if random_count > 0:
        X[pos:pos + random_count, :] = lb + rng.random((random_count, dim)) * (ub - lb)
        pos += random_count

    return np.clip(X, lb, ub)


# =========================================================================
# 6. Result container
# =========================================================================
@dataclass
class MOSMA3Result:
    X: np.ndarray                  # final population decision vectors (N, dim)
    F: np.ndarray                  # final population objective values (N, n_obj)
    pareto_X: np.ndarray           # non-dominated subset of X
    pareto_F: np.ndarray           # non-dominated subset of F
    reference_points: np.ndarray   # Das-Dennis reference directions used
    elapsed: float                 # wall-clock seconds
    n_iter: int
    pop_size: int
    history: list = field(default_factory=list)  # optional per-gen ND count log


# =========================================================================
# 7. Main callable optimizer
# =========================================================================
def mosma3(
    objfun: ObjFun,
    dim: int,
    n_obj: int,
    lb: ArrayLike,
    ub: ArrayLike,
    pop_size: Optional[int] = None,
    H: int = 13,
    max_iter: int = 300,
    seed: Optional[int] = None,
    ishow: int = 0,
    init: str = "random",
    ideal_dec_func: Optional[Callable[[int], np.ndarray]] = None,
    random_frac: Optional[float] = None,
    oracle_sma_pop: int = 20,
    oracle_sma_iter: int = 50,
    X0: Optional[np.ndarray] = None,
) -> MOSMA3Result:
    """Run MOSMA-III to approximate the Pareto front of a multi-objective
    minimisation problem.

    Parameters
    ----------
    objfun : callable
        Vectorised objective function. Must accept an (N, dim) array of
        decision vectors and return an (N, n_obj) array of objective
        values (all objectives are minimised).
    dim : int
        Number of decision variables.
    n_obj : int
        Number of objectives (M).
    lb, ub : float or array-like of length `dim`
        Lower / upper bounds of the decision variables.
    pop_size : int, optional
        Population size. If None, it is set automatically to the number
        of Das-Dennis reference points generated from (n_obj, H).
    H : int, default 13
        Das-Dennis divisions parameter (controls reference-point density
        and, if `pop_size` is None, the population size).
    max_iter : int, default 300
        Number of generations.
    seed : int, optional
        Random seed for reproducibility (uses NumPy's Generator API).
    ishow : int, default 0
        If > 0, prints the number of non-dominated solutions every
        `ishow` generations. 0 = silent.
    init : {"random", "scout", "oracle"}, default "random"
        Population initialisation strategy.
          - "random": uniform random init.
          - "scout" : localized per-objective scout search seeding. Works
                      for any black-box objective function, no extra
                      information required.
          - "oracle": seeds groups of the population around each
                      objective's near-ideal point. If `ideal_dec_func` is
                      given, its output is used directly. If it is left as
                      None, the oracle points are found automatically by
                      running single-objective SMA (Slime Mould Algorithm)
                      once per objective (see `oracle_sma_pop`,
                      `oracle_sma_iter`).
    ideal_dec_func : callable, optional
        Only used when init="oracle". A function `f(group_size) ->
        (n_obj * group_size, dim) array` returning, for each objective in
        turn, `group_size` decision vectors near that objective's
        individual optimum (called once with `group_size` and expected
        to return the concatenation over all M objectives). If None and
        init="oracle", this is derived automatically via single-objective
        SMA runs on `objfun` (one run per objective).
    random_frac : float in [0, 1], optional
        Only used when init="oracle". Fraction of the initial population
        that is plain uniform-random; the remainder (1 - random_frac) is
        split as evenly as possible across the n_obj objectives and seeded
        around each objective's oracle point(s) with Gaussian noise (scaled
        to the search range) for diversity. E.g. random_frac=0.3 with 5
        objectives puts 30% of the population at random and spreads the
        other 70% equally over the 5 objectives (14% each) around their
        respective oracle points. If None, defaults to 1/(n_obj + 1),
        matching the original equal-groups behaviour.
    oracle_sma_pop, oracle_sma_iter : int, default 20, 50
        Population size / iteration count for each of the automatic
        single-objective SMA runs used to build the oracle when
        `ideal_dec_func` is not supplied (init="oracle" only).
    X0 : np.ndarray, optional
        Explicit initial population (N, dim); overrides `init` entirely.

    Returns
    -------
    MOSMA3Result
        Dataclass with the final population, the extracted Pareto-optimal
        subset, the reference points used, and timing/metadata.
    """
    rng = np.random.default_rng(seed)

    lb_arr = np.broadcast_to(np.asarray(lb, dtype=float), (dim,)).copy()
    ub_arr = np.broadcast_to(np.asarray(ub, dtype=float), (dim,)).copy()

    Zref = generate_reference_points(n_obj, H)
    N = pop_size if pop_size is not None else Zref.shape[0]
    if ishow > 0:
        print(f"Population size N = {N} | Reference points = {Zref.shape[0]}")

    # ---- initial population -------------------------------------------------
    if X0 is not None:
        X = np.clip(np.asarray(X0, dtype=float), lb_arr, ub_arr)
        if X.shape[0] != N:
            raise ValueError(f"X0 has {X.shape[0]} rows but pop_size/ecosize is {N}")
    elif init == "random":
        X = _random_init(N, dim, lb_arr, ub_arr, rng)
    elif init == "scout":
        X = _scout_init(N, dim, n_obj, lb_arr, ub_arr, objfun, rng)
    elif init == "oracle":
        if ideal_dec_func is None:
            if ishow > 0:
                print("No ideal_dec_func supplied: deriving oracle points "
                      f"via single-objective SMA ({n_obj} runs, "
                      f"pop={oracle_sma_pop}, iters={oracle_sma_iter})...")
            ideal_dec_func = _auto_oracle_dec_func(
                objfun, dim, n_obj, lb_arr, ub_arr, rng,
                sma_pop=oracle_sma_pop, sma_iter=oracle_sma_iter,
            )
        X = _oracle_init(N, dim, n_obj, lb_arr, ub_arr, ideal_dec_func, rng,
                          random_frac=random_frac)
    else:
        raise ValueError(f"Unknown init strategy: {init!r}")

    Obj = np.asarray(objfun(X), dtype=float)

    Pop = environmental_selection_rd(np.hstack([X, Obj]), N, n_obj, dim, Zref, rng)
    X, Obj = Pop[:, :dim], Pop[:, dim:dim + n_obj]

    weight = np.ones((N, dim))
    history = []

    t0 = time.perf_counter()
    for it in range(1, max_iter + 1):
        rank, _ = fast_non_dominated_sort(Obj)
        normObj = normalize_objectives_01(Obj)
        scalar_score = rank.astype(float) + normObj.mean(axis=1)

        SmellIndex = np.argsort(scalar_score, kind="stable")
        SmellOrder = scalar_score[SmellIndex]

        bestFitness = SmellOrder[0]
        worstFitness = SmellOrder[-1]
        S = bestFitness - worstFitness + np.finfo(float).eps

        # ---- weight update (vectorised) ----
        r = rng.random(N)
        ratio = (bestFitness - SmellOrder) / S + 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            log_ratio = np.log10(ratio)
        k = np.arange(N)
        factor = np.where(k < N / 2.0, 1 + r * log_ratio, 1 - r * log_ratio)
        weight[SmellIndex, :] = factor[:, None]

        a = np.arctanh(np.clip(-(it / max_iter) + 1, -1 + 1e-12, 1 - 1e-12))
        b = 1 - it / max_iter
        BestX = X[SmellIndex[0], :]

        # ---- candidate generation (vectorised) ----
        reinit_mask = rng.random(N) < 0.03
        p = np.tanh(np.abs(scalar_score - bestFitness))
        vb = -a + 2 * a * rng.random((N, dim))
        vc = -b + 2 * b * rng.random((N, dim))
        A_idx = rng.integers(0, N, size=N)
        B_idx = rng.integers(0, N, size=N)
        use_vb = rng.random(N) < p

        v = np.where(use_vb[:, None], vb, vc)
        newX = BestX + v * (weight * X[A_idx, :] - X[B_idx, :])
        rand_X = lb_arr + rng.random((N, dim)) * (ub_arr - lb_arr)
        SolX = np.where(reinit_mask[:, None], rand_X, newX)
        SolX = np.clip(SolX, lb_arr, ub_arr)

        SolObj = np.asarray(objfun(SolX), dtype=float)

        Combined = np.vstack([np.hstack([X, Obj]), np.hstack([SolX, SolObj])])
        Pop = environmental_selection_rd(Combined, N, n_obj, dim, Zref, rng)
        X, Obj = Pop[:, :dim], Pop[:, dim:dim + n_obj]

        if ishow > 0 and it % ishow == 0:
            rank_now, _ = fast_non_dominated_sort(Obj)
            nd = int(np.sum(rank_now == 1))
            history.append((it, nd))
            print(f"Generation: {it:4d} | ND solutions: {nd:4d}")

    elapsed = time.perf_counter() - t0

    rank_final, _ = fast_non_dominated_sort(Obj)
    pareto_mask = rank_final == 1

    return MOSMA3Result(
        X=X,
        F=Obj,
        pareto_X=X[pareto_mask],
        pareto_F=Obj[pareto_mask],
        reference_points=Zref,
        elapsed=elapsed,
        n_iter=max_iter,
        pop_size=N,
        history=history,
    )

