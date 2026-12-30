import matplotlib.pyplot as plt
import numpy as np
import math
import random
from bisect import bisect_right
from functools import lru_cache
from itertools import accumulate

#Parameters
PI_S = 4.0 #yield of stag
PI_H = 1.0 #yield of hare
MU = 1e-3  #mutation rate
N = 32     #population size
G = 5      #group size
M = 4      #minimum number of stag hunters required for a successful hunt

#0 = Story 1/Hare
#1 = Story 2/Stag
strategies = [
    (0,0,0),   # 1: (H,H,1)
    (0,0,1),   # 2: (H,H,2)
    (0,1,0),   # 3: (H,S,1)
    (0,1,1),   # 4: (H,S,2)
    (1,0,0),   # 5: (S,H,1)
    (1,0,1),   # 6: (S,H,2)
    (1,1,0),   # 7: (S,S,1)
    (1,1,1)    # 8: (S,S,2)
]

labels = [
    "(H,H,1)",
    "(H,H,2)",
    "(H,S,1)",
    "(H,S,2)",
    "(S,H,1)",
    "(S,H,2)",
    "(S,S,1)",
    "(S,S,2)"
]

def hunting_round(population, switch_prob=0.0, sunk_cost=0.0):
    hunting_group = np.random.choice(len(population), G, replace=False)

    # 1. Groupthink
    group_representative = np.random.choice(hunting_group)
    group_belief = strategies[population[group_representative]][2]

    # 2. Action chosen based on group_belief
    all_actions = [strategies[population[i]][group_belief] for i in hunting_group]
    stag_count = sum(all_actions)

    # 3. Payoff distribution
    payoffs = np.zeros(G)
    for i, action in enumerate(all_actions):
        if action == 0:
            payoffs[i] = PI_H
        else:
            payoffs[i] = PI_S if stag_count >= M else 0.0

    # 4. Extnesion: Active Preference Switching
    if switch_prob > 0:
        for i, agent_idx in enumerate(hunting_group):
            strat_idx = population[agent_idx]
            if strategies[strat_idx][2] != group_belief:
                if (payoffs[i] - sunk_cost) > PI_H and np.random.rand() < switch_prob:
                    population[agent_idx] = strat_idx ^ 1
                    payoffs[i] -= sunk_cost 

    return hunting_group, payoffs


def moran_step(population, omega, switch_prob=0.0, sunk_cost=0.0):
    total_payoff = np.zeros(N)
    participation = np.zeros(N)

    for _ in range(20):
        hunting_group, payoffs = hunting_round(population, switch_prob, sunk_cost)
        participation[hunting_group] += 1
        total_payoff[hunting_group] += payoffs

    avg_payoff = np.divide(
        total_payoff, participation,
        out=np.zeros_like(total_payoff),
        where=participation > 0
    )

    fitness = 1.0 + omega * avg_payoff
    probs = fitness / np.sum(fitness)

    parent_idx = np.random.choice(N, p=probs)
    child_strat = population[parent_idx]

    if np.random.rand() < MU:
        other_strategies = [s for s in range(len(strategies)) if s != child_strat]
        child_strat = np.random.choice(other_strategies)

    death_idx = np.random.randint(N)
    population[death_idx] = child_strat


def exact_payoffs(counts):
    #Exact expected payoff per strategy given population
    strats = np.array(strategies)
    A1, A2, U = strats[:, 0], strats[:, 1], strats[:, 2]
    total_combos = math.comb(N - 1, G - 1)
    payoffs = np.zeros(len(strategies))

    # Recursief over alle combinaties van (G-1) mede-jagers
    def walk(idx, rem_slots, rem_pop, combo):
        if idx == len(strategies):
            if rem_slots == 0:
                return [combo]
            return []
        out = []
        max_k = min(rem_slots, rem_pop[idx])
        for k in range(max_k + 1):
            out.extend(walk(idx + 1, rem_slots - k, rem_pop, combo + [k]))
        return out

    for s in range(len(strategies)):
        if counts[s] == 0:
            continue
        rem = counts.copy()
        rem[s] -= 1
        expected = 0.0
        for c in walk(0, G - 1, rem, []):
            c = np.array(c)
            prob = math.prod(math.comb(rem[j], c[j]) for j in range(len(strategies))) / total_combos
            p_b2 = (c @ U + U[s]) / G
            p_b1 = 1.0 - p_b2

            pay_1 = PI_H if A1[s] == 0 else (PI_S if (c @ A1 + 1) >= M else 0.0)
            pay_2 = PI_H if A2[s] == 0 else (PI_S if (c @ A2 + 1) >= M else 0.0)
            expected += prob * (p_b1 * pay_1 + p_b2 * pay_2)
        payoffs[s] = expected

    return payoffs

def exact_moran_step(counts, omega):
    #execute 1 exact Moran-stap
    fitness = 1.0 + omega * exact_payoffs(counts)
    birth_probs = (fitness * counts) / np.sum(fitness * counts)
    parent = np.random.choice(len(strategies), p=birth_probs)

    if np.random.rand() < MU:
        others = [s for s in range(len(strategies)) if s != parent]
        child = np.random.choice(others)
    else:
        child = parent

    death = np.random.choice(len(strategies), p=counts / N)
    counts[death] -= 1
    counts[child] += 1

# Faster version of the Moran step; the model itself is unchanged
# 1) payoffs are cached for each population state
# 2) parent and death are drawn using cumulative sums and binary search instead of random.choice with is much faster for only 8 options
# Note: call cached_payoffs.cache_clear() to clear the cache if you change N, G, M, PI_H, PI_S, or strategies

@lru_cache(maxsize=None)
def cached_payoffs(counts):
    return exact_payoffs(np.array(counts)).tolist()

def exact_moran_step_cached(counts, omega):
    pay = cached_payoffs(tuple(counts))
    cum = list(accumulate(n * (1 + omega * p) for n, p in zip(counts, pay)))
    parent = bisect_right(cum, random.random() * cum[-1])
    child = parent
    if random.random() < MU:
        child = random.choice([s for s in range(len(strategies)) if s != parent])
    death = bisect_right(list(accumulate(counts)), random.randrange(N))
    counts[death] -= 1
    counts[child] += 1