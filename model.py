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

def hunting_round(population):
        #random G(5) from population (no replace!)
    hunting_group = np.random.choice(len(population), G, replace = False)

    #1. Groupthink: one group representative will be chosen randomly from the hunting_group 
    group_representative = np.random.choice(hunting_group)
    rep_strat_idx = population[group_representative]
    rep_strategy = strategies[rep_strat_idx]

        #story 1 of 2 gets chosen
    group_belief = rep_strategy[2]

    #2. Gedragsregel per jager gekozen base on group_belief
    all_actions = []
    for i in hunting_group:
        strat_idx = population[i] #which strategy has this person (from 0 - 7)
        action = strategies[strat_idx][group_belief] #which action of i belongs to groupsbelief (hare/stag)
        all_actions.append(action) #add all these actions in the list
    
    #Na deze loop is all_actions een lijst met vijf 0/1 [0, 1, 1, 1, 1].

    stag_count = sum(all_actions) # 0 + 1 + 1 + 1 + 1 = 4 -> 0 wordt geskipt

    #3. Payoff distribution:
    payoffs = np.zeros(G)
    for i, action in enumerate(all_actions):
        if action == 0:
            payoffs[i] = PI_H
        else: 
            if stag_count >= M:
                payoffs[i] = PI_S
            else:
                payoffs[i] = 0.0
    
    #4. Expansion: Active Preference Switching (

    return hunting_group, payoffs

def moran_step(population, omega):
    total_payoff = np.zeros(N) #how much did person X win
    participation = np.zeros(N) #how many times did person X participate 
    
    #5. Average pay_off calculation => total_payoff / participation

    for _ in range(20):
        hunting_group, payoffs = hunting_round(population)
        participation[hunting_group] += 1       #participatie per ronde met 1 verhogen
        total_payoff[hunting_group] += payoffs     #payoff per ronde van person X optelen 
    
    #result: average pay_off per person in an array fe: [1.0, 2.5, 0.0, 4.0, ...]
    avg_payoff = np.divide(total_payoff, participation, out=np.zeros_like(total_payoff), where=participation > 0 )

    #6. Calculate the fitness of each person & birth probabilities 
        #Moran-proces bepaalt wie de grootste kans krijgt om zich voort te planten.
    fitness = 1 + omega * avg_payoff
    probs = fitness / np.sum(fitness)

    #7. Birth and mutation
        #child choses strategy of parent with highest fitness
    parent_idx = np.random.choice(N, p=probs) #weighted by  fitness
    child_strat = population[parent_idx]

    if np.random.rand() < MU:
        other_strategies = [s for s in range(len(strategies)) if s != child_strat]
        child_strat = np.random.choice(other_strategies) #bij mutatie een random andere strategie kiezen buiten zijn eigen 
    
    #8. Death (replace a random individual from the population)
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