from __future__ import annotations

# IG = Information Geometry (informaciona geometrija) 

"""
inspiration / upgrade  <--->  inspiracija / nadogradnja


Dragan Stošić / dva rada LUCES / ESP32 osvetljenje: 

1. Empirijska IG: Fisher metric, Multi-Chart (kad signal padne prelaz chartova), Christoffel / Levi-Civita, Histerezis.
https://zenodo.org/records/20094759
(DOI 10.5281/zenodo.20094759) — Fisher, chartovi, Christoffel, histerezis.

2. Ceo experimentalni sloj (paper + data + PVS) — ovo je „journal-ready“ paket. 
isti Manifold + mikro-ekscitacija + Fisher-preconditioned kontrola (A/B −25% jitter) + PVS dokazi + senzorski CSV.
https://zenodo.org/records/20389804
(novija PDF verzija: https://zenodo.org/records/20393695)
Naslov: Excitation-Dependent Observability Geometry…
Sadrži: paper 15 str, 6 CSV (boot…), serial logovi, PVS dokazi, A/B Boot 291 (GEO −25% jitter).
"""


"""
Fisher metrika na porodici raspodela nad istorijom (npr. frekvencije / uslovne raspodele)
multi-chart kad „observabilnost“ padne (npr. drugačiji režim / era)
natural gradient (Fisher precondition) ako nešto optimizujem 
histerezis putanja kroz vreme
mikro-ekscitacija (loto ne možeš da „probudiš“ kao lampu); PVS dokazi.
"""



"""
ugao BRIGHT/CCT → next

rotacija tangente (novi PDF: BRIGHT vs CCT sensitivity directions).

Paper: excitation policies rotate the empirical tangent vector; angle between
normalized sensitivity vectors under brightness vs CCT.

sB[y], sC[y] = Δρ skorovi BRIGHT / CCT (kao v11).
  ûB = sB / ||sB||, ûC = sC / ||sC||   (bez ban)

  θ = arccos(clip(ûB·ûC, -1, 1))
  skor = 0.5 sB + 0.5 sC + α · (ûB − ûC)∘sign   (komponenta rotacije)

Praktično: score[y] = 0.5*sB[y] + 0.5*sC[y] + β*(sB[y]-sC[y])
  β = sin(θ)  — jača rotacija → veći weight razlike kanala

Ban last; next; štampa θ. CSV ceo, seed=39.
"""



import csv
from collections import Counter
from itertools import combinations
from math import acos
from pathlib import Path

import numpy as np

SEED = 39
FRONT_N = 39
FRONT_SELECT = 7
MIN_PAIR = 20
CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "loto7_4650_k56.csv"

np.random.seed(SEED)


def load_draws(csv_path: Path = CSV_PATH) -> np.ndarray:
    draws = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if len(row) < FRONT_SELECT:
                continue
            try:
                draw = sorted(int(x.strip()) for x in row[:FRONT_SELECT])
            except ValueError:
                continue
            if len(draw) == FRONT_SELECT and all(1 <= x <= FRONT_N for x in draw):
                if len(set(draw)) == FRONT_SELECT:
                    draws.append(draw)
    if not draws:
        raise ValueError(f"Nema validnih kola u {csv_path}")
    return np.array(draws, dtype=int)


def global_p(draws: np.ndarray) -> np.ndarray:
    cnt = Counter(draws.reshape(-1).tolist())
    n_slots = len(draws) * FRONT_SELECT
    return np.array([cnt.get(i, 0) / n_slots for i in range(1, FRONT_N + 1)], dtype=float)


def pair_transition_tables(draws: np.ndarray) -> tuple[dict, dict]:
    present = np.zeros((len(draws), FRONT_N), dtype=np.uint8)
    for i, d in enumerate(draws):
        for x in d.tolist():
            present[i, int(x) - 1] = 1
    pair_count: dict[tuple[int, int], int] = {}
    pair_next: dict[tuple[int, int], np.ndarray] = {}
    for t in range(len(draws) - 1):
        xs = np.where(present[t] == 1)[0]
        ys = np.where(present[t + 1] == 1)[0]
        for a, b in combinations(xs.tolist(), 2):
            key = (a, b) if a < b else (b, a)
            pair_count[key] = pair_count.get(key, 0) + 1
            if key not in pair_next:
                pair_next[key] = np.zeros(FRONT_N, dtype=np.float64)
            for yi in ys:
                pair_next[key][yi] += 1.0
    return pair_count, pair_next


def conditional_from_query_pairs(
    query: list[int],
    pair_count: dict,
    pair_next: dict,
    min_pair: int = MIN_PAIR,
) -> np.ndarray:
    carriers = sorted(int(x) - 1 for x in query)
    masses = []
    for a, b in combinations(carriers, 2):
        key = (a, b)
        c = pair_count.get(key, 0)
        if c < min_pair:
            continue
        masses.append(pair_next[key] / float(c))
    if not masses:
        for a, b in combinations(carriers, 2):
            key = (a, b)
            c = pair_count.get(key, 0)
            if c <= 0:
                continue
            masses.append(pair_next[key] / float(c))
    if not masses:
        mass = np.ones(FRONT_N, dtype=np.float64)
    else:
        mass = np.mean(np.stack(masses, axis=0), axis=0)
    mass = mass + 1e-6
    return mass / mass.sum()


def observability(p_cond: np.ndarray, p_glob: np.ndarray) -> float:
    return float(np.linalg.norm(p_cond - p_glob))


def zone(n: int) -> str:
    if n <= 13:
        return "low"
    if n <= 26:
        return "mid"
    return "high"


def vec_bright_cct(
    last: list[int],
    rho0: float,
    p_glob: np.ndarray,
    pair_count: dict,
    pair_next: dict,
    ban: set[int],
) -> tuple[np.ndarray, np.ndarray]:
    sB = np.zeros(FRONT_N)
    sC = np.zeros(FRONT_N)
    pivots = {min(last), max(last)}
    for y in range(1, FRONT_N + 1):
        if y in ban:
            continue
        # BRIGHT
        db = []
        for x in pivots:
            q = sorted((set(last) - {x}) | {y})
            if len(q) != FRONT_SELECT:
                continue
            db.append(
                observability(
                    conditional_from_query_pairs(q, pair_count, pair_next), p_glob
                )
                - rho0
            )
        sB[y - 1] = float(np.mean(db)) if db else 0.0
        # CCT
        dc = []
        zy = zone(y)
        for x in last:
            if zone(x) == zy:
                continue
            q = sorted((set(last) - {x}) | {y})
            if len(q) != FRONT_SELECT:
                continue
            dc.append(
                observability(
                    conditional_from_query_pairs(q, pair_count, pair_next), p_glob
                )
                - rho0
            )
        sC[y - 1] = float(np.mean(dc)) if dc else 0.0
    return sB, sC


def tangent_angle(sB: np.ndarray, sC: np.ndarray, ban: set[int]) -> float:
    mask = np.ones(FRONT_N, dtype=bool)
    for x in ban:
        mask[x - 1] = False
    b, c = sB[mask].copy(), sC[mask].copy()
    nb, nc = np.linalg.norm(b), np.linalg.norm(c)
    if nb < 1e-18 or nc < 1e-18:
        return 0.0
    cosang = float(np.clip(np.dot(b, c) / (nb * nc), -1.0, 1.0))
    return float(acos(cosang))


def number_scores(sB: np.ndarray, sC: np.ndarray, theta: float, ban: set[int]) -> dict[int, float]:
    beta = float(np.sin(theta))
    out = {}
    for i in range(FRONT_N):
        n = i + 1
        if n in ban:
            out[n] = -1e18
        else:
            out[n] = 0.5 * float(sB[i]) + 0.5 * float(sC[i]) + beta * float(sB[i] - sC[i])
    return out


def _combo_fit(
    combo: list[int],
    score: dict[int, float],
    target_sum: float,
    pos_means: list[float],
    target_odd: float,
    ban: set[int],
) -> float:
    nums = sorted(combo)
    if any(x in ban for x in nums):
        return -1e18
    s = sum(score[x] for x in nums)
    s -= 0.08 * abs(sum(nums) - target_sum)
    s -= 0.04 * sum(abs(nums[i] - pos_means[i]) for i in range(FRONT_SELECT))
    odd = sum(1 for x in nums if x % 2)
    s -= 0.3 * abs(odd - target_odd)
    return s


def predict_next(draws: np.ndarray, score: dict[int, float], ban: set[int]) -> list[int]:
    ranked = sorted((n for n in score if n not in ban), key=lambda n: (-score[n], n))
    target_sum = float(draws.sum(axis=1).mean())
    pos_means = [float(draws[:, i].mean()) for i in range(FRONT_SELECT)]
    target_odd = float(np.mean([sum(1 for x in d if x % 2) for d in draws]))

    candidates = [sorted(ranked[:FRONT_SELECT])]
    for start in range(0, min(20, len(ranked) - FRONT_SELECT + 1)):
        candidates.append(sorted(ranked[start : start + FRONT_SELECT]))

    best, best_fit = None, -1e18
    for base in candidates:
        fit = _combo_fit(base, score, target_sum, pos_means, target_odd, ban)
        if fit > best_fit:
            best_fit, best = fit, list(base)
        for i in range(FRONT_SELECT):
            for repl in ranked[:30]:
                cand = sorted(set(base[:i] + base[i + 1 :] + [repl]))
                if len(cand) != FRONT_SELECT:
                    continue
                fit = _combo_fit(cand, score, target_sum, pos_means, target_odd, ban)
                if fit > best_fit:
                    best_fit, best = fit, cand
    return best if best is not None else sorted(ranked[:FRONT_SELECT])


def run_ig_02_v14(csv_path: Path = CSV_PATH) -> None:
    draws = load_draws(csv_path)
    last = [int(x) for x in draws[-1].tolist()]
    ban = set(last)
    p_glob = global_p(draws)
    pair_count, pair_next = pair_transition_tables(draws)
    rho0 = observability(
        conditional_from_query_pairs(last, pair_count, pair_next), p_glob
    )
    sB, sC = vec_bright_cct(last, rho0, p_glob, pair_count, pair_next, ban)
    theta = tangent_angle(sB, sC, ban)
    score = number_scores(sB, sC, theta, ban)
    combo = predict_next(draws, score, ban)

    print(f"CSV: {csv_path.name}")
    print(f"Kola: {len(draws)} | seed={SEED} | ig_02_v14 tangent rotation")
    print(f"last: {last}")
    print()
    print("=== tangent ===")
    print(
        {
            "theta_rad": round(theta, 6),
            "theta_deg": round(theta * 180.0 / np.pi, 4),
            "sin_theta": round(float(np.sin(theta)), 6),
            "rho0": round(rho0, 6),
        }
    )
    print()
    ranked = sorted(
        ((n, float(score[n])) for n in range(1, FRONT_N + 1) if n not in ban),
        key=lambda t: (-t[1], t[0]),
    )
    print("=== top12 skor (ban last) ===")
    print([(n, round(sc, 6)) for n, sc in ranked[:12]])
    print()
    print("=== next (ig_02_v14) ===")
    print("next:", combo)


if __name__ == "__main__":
    run_ig_02_v14()



"""
CSV: loto7_4650_k56.csv
Kola: 4650 | seed=39 | ig_02_v14 tangent rotation
last: [4, 5, 6, 11, 12, 18, 28]

=== tangent ===
{'theta_rad': 0.873902, 'theta_deg': 50.0709, 'sin_theta': 0.766839, 'rho0': 0.00974}

=== top12 skor (ban last) ===
[(19, 0.001192), (29, 0.001061), (26, 0.000918), (38, 0.000577),(36, 0.000499), (35, 0.000383), (17, 0.000229), (2, 0.000212), (13, 0.00017), (31, 0.000141), (27, 6.1e-05), (25, 5e-06)]

=== next (ig_02_v14) ===
next: [3, 9, 14, 21, 26, 30, 37]
"""
