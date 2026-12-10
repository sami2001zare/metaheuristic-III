"""Evolutionary search over the feature mask + hyper-parameters (NSGA-II).

Genome
------
* ``mask``: boolean vector over the *group* switches (one bit per feature family such
  as ``fam:z`` and one per input column such as ``col:rsi_14``).  At least one feature
  family must stay on, so a genome always maps to a usable feature matrix.
* ``params``: mixed integer/real hyper-parameters from ``core.SEARCH_SPACE``.

Objectives (both maximised)
---------------------------
1. fitness   = mean official score over purged walk-forward folds, minus a small
   parsimony penalty ``PARsimONY * n_features / n_features_total``.
2. complexity = number of active features (minimised).

A Pareto front lets the analyst see the accuracy/complexity trade-off instead of a
single arbitrary blend; the *champion* used for the package is the front member with
the best fitness and, among near-equal fitness values, the smallest feature set.

Why an EA here: the search space is mixed, non-convex and partly discontinuous
(feature subsets change the input distribution entirely), the evaluation is noisy, and
the budget is a few hundred fits.  A genetic algorithm handles a mixed encoding, needs
no gradient and returns a whole population of diverse solutions in one run - which we
compare against a random search of identical budget (``RandomSearchControl``) so that
the "did evolution actually help?" question is answered empirically.
"""

from __future__ import annotations

import time

import numpy as np

from training import core

PARSIMONY = 0.06          # fitness penalty per active feature share


def switches_of(ds) -> list:
    """Genome bit order: all ``fam:`` switches first, then all ``col:`` switches.

    The order is derived from the *current* feature library, so it changes whenever a new
    feature family is added.  Never persist a boolean mask across such a change - persist
    the selected column names instead (``training/finalize.py`` does exactly that, and
    ``training/champion.py`` converts an old mask by name).
    """
    fam = sorted(g for g in ds.groups if g.startswith("fam:"))
    col = sorted(g for g in ds.groups if g.startswith("col:"))
    return fam + col


class Evaluator:
    """Fitness function: mean purged-walk-forward score for one genome."""

    def __init__(self, ds, folds, seed=0, n_jobs=2, light=0.6, max_rows=30000,
                 cache=True, verbose=True):
        self.ds = ds
        self.switches = switches_of(ds)
        self.folds = [(np.asarray(t), np.asarray(e)) for t, e in folds]
        self.seed = seed
        self.n_jobs = n_jobs
        self.light = light
        self.max_rows = max_rows
        self.cache = {} if cache else None
        self.verbose = verbose
        self.calls = 0
        self.seconds = 0.0
        self.history = []

    # ---- genome helpers --------------------------------------------------------
    def columns_of(self, mask: np.ndarray) -> np.ndarray:
        cols = np.zeros(self.ds.X.shape[1], dtype=bool)
        for k, g in enumerate(self.switches):
            if mask[k]:
                cols[self.ds.groups[g]] = True
        return np.flatnonzero(cols)

    def _subsample(self, pos, max_rows):
        if len(pos) <= max_rows:
            return pos
        return pos[:: int(np.ceil(len(pos) / max_rows))]

    def evaluate(self, mask: np.ndarray, params: dict) -> dict:
        key = (tuple(np.asarray(mask, dtype=bool).tolist()),
               tuple(sorted((k, round(float(v), 6)) for k, v in params.items() if k != "model")),
               params["model"])
        if self.cache is not None and key in self.cache:
            return self.cache[key]
        cols = self.columns_of(mask)
        X = self.ds.X[:, cols]
        fms = []
        t0 = time.time()
        for tr, ev in self.folds:
            trk = self._subsample(tr[self.ds.labelled[tr]], self.max_rows)
            evk = ev[self.ds.labelled[ev]]
            if len(trk) < 300 or len(evk) < 50:
                continue
            met, _, _ = core.fold_train_eval(X, self.ds.y, trk, evk, params, seed=self.seed,
                                             n_jobs=self.n_jobs, light=self.light)
            fms.append(met)
        if not fms:
            res = {"fitness": -1.0, "score_mean": 0.0, "n_features": int(len(cols)), "params": params}
        else:
            agg = core.aggregate(fms)
            pen = PARSIMONY * len(cols) / self.ds.X.shape[1]
            res = {
                "fitness": agg["score_mean"] - pen,
                "score_mean": agg["score_mean"],
                "score_mean_std": agg["score_mean_std"],
                "auc": agg["auc"],
                "macro_f1": agg["macro_f1"],
                "mcc": agg["mcc"],
                "penalty": pen,
                "n_features": int(len(cols)),
                "params": params,
            }
        self.calls += 1
        self.seconds += time.time() - t0
        res["mask"] = np.asarray(mask, dtype=bool)
        self.history.append({"call": self.calls, "fitness": res["fitness"],
                             "n_features": res["n_features"], "model": params["model"],
                             "seconds": time.time() - t0, "t": time.strftime("%H:%M:%S")})
        if self.cache is not None:
            self.cache[key] = res
        if self.verbose:
            print(f"  [{self.calls:>3}] fit={res['fitness']:.4f} score={res['score_mean']:.4f} "
                  f"nfeat={res['n_features']:>3} model={params['model']:<5} "
                  f"({time.time() - t0:.1f}s)", flush=True)
        return res


class NSGA2:
    """Small, dependency-free NSGA-II over (feature mask, hyper-parameters)."""

    def __init__(self, evaluator: Evaluator, pop_size=16, generations=6, seed=0,
                 crossover=0.7, mutation=0.2, elitism=4, models=None, log=None):
        self.ev = evaluator
        self.switches = evaluator.switches
        self.pop_size = pop_size
        self.generations = generations
        self.rng = np.random.default_rng(seed)
        self.crossover = crossover
        self.mutation = mutation
        self.elitism = elitism
        self.models = list(models or core.SHIPPABLE_ZOO)
        self.log = log if log is not None else []
        self.evaluations = []

    # ---- genome construction ---------------------------------------------------
    def random_genome(self):
        mask = self.rng.random(len(self.switches)) < 0.6
        gen = {
            "mask": mask,
            "params": core.sample_params(self.rng, model=self.models[int(self.rng.integers(len(self.models)))]),
        }
        if not gen["mask"][self._family_slice()].any():
            gen["mask"][self._family_slice()] = True
        return gen

    def _family_slice(self):
        fam = [i for i, s in enumerate(self.switches) if s.startswith("fam:")]
        return np.array(fam if fam else range(len(self.switches)))

    def mutate(self, gen):
        mask = gen["mask"].copy()
        p = gen["params"].copy()
        flip = self.rng.random(len(mask)) < self.mutation
        if flip.any():
            mask ^= flip
        fams = self._family_slice()
        if not mask[fams].any():
            mask[int(self.rng.choice(fams))] = True
        if self.rng.random() < self.mutation:
            p["model"] = self.models[int(self.rng.integers(len(self.models)))]
        for k, spec in core.SEARCH_SPACE.items():
            if k == "model" or self.rng.random() > self.mutation:
                continue
            kind = spec[0]
            if kind == "int":
                step = max(1, int((spec[2] - spec[1]) * 0.15))
                p[k] = int(np.clip(p[k] + self.rng.integers(-step, step + 1), spec[1], spec[2]))
            elif kind == "float":
                span = spec[2] - spec[1]
                p[k] = float(np.clip(p[k] + self.rng.normal(0, 0.2 * span), spec[1], spec[2]))
        p["learning_rate"] = float(np.clip(p["learning_rate"], 0.01, 0.3))
        p["reg_lambda"] = float(np.clip(p["reg_lambda"], 1e-3, 10.0))
        return {"mask": mask, "params": p}

    def crossover_genomes(self, a, b):
        if self.rng.random() > self.crossover:
            return {"mask": a["mask"].copy(), "params": dict(a["params"])}
        take = self.rng.random(len(a["mask"])) < 0.5
        mask = np.where(take, a["mask"], b["mask"])
        fams = self._family_slice()
        if not mask[fams].any():
            mask[fams] = True
        pa, pb = a["params"], b["params"]
        params = {}
        for k, spec in core.SEARCH_SPACE.items():
            if k == "model":
                params[k] = pa[k] if self.rng.random() < 0.5 else pb[k]
            elif self.rng.random() < 0.5:
                params[k] = pa[k]
            else:
                params[k] = pb[k]
        return {"mask": mask, "params": params}

    # ---- NSGA-II machinery -----------------------------------------------------
    def _objectives(self, res):
        return (res["fitness"], -res["n_features"])      # both maximised

    def _dominates(self, x, y):
        return all(a >= b for a, b in zip(x, y)) and any(a > b for a, b in zip(x, y))

    def _non_dominated_fronts(self, objs):
        """Return a list of fronts, each a list of indices into ``objs``."""
        m = len(objs)
        dominated_by = [0] * m
        dominates = [[] for _ in range(m)]
        for i in range(m):
            for j in range(i + 1, m):
                if self._dominates(objs[i], objs[j]):
                    dominates[i].append(j)
                    dominated_by[j] += 1
                elif self._dominates(objs[j], objs[i]):
                    dominates[j].append(i)
                    dominated_by[i] += 1
        fronts, current = [], [i for i in range(m) if dominated_by[i] == 0]
        while current:
            fronts.append(current)
            nxt = []
            for i in current:
                for j in dominates[i]:
                    dominated_by[j] -= 1
                    if dominated_by[j] == 0:
                        nxt.append(j)
            current = nxt
        return fronts

    def _crowding(self, objs):
        n = len(objs)
        dist = np.zeros(n)
        if n <= 2:
            return np.full(n, np.inf)
        for o in range(len(objs[0])):
            vals = np.array([ob[o] for ob in objs])
            order = np.argsort(vals)
            dist[order[0]] = dist[order[-1]] = np.inf
            span = vals.max() - vals.min()
            if span <= 0:
                continue
            for k in range(1, n - 1):
                dist[order[k]] += (vals[order[k + 1]] - vals[order[k - 1]]) / span
        return dist

    def run(self):
        pop = [self.random_genome() for _ in range(self.pop_size)]
        results = [self.ev.evaluate(g["mask"], g["params"]) for g in pop]

        for gen in range(self.generations):
            objs = [self._objectives(r) for r in results]
            fronts = self._non_dominated_fronts(objs)
            rank = np.zeros(len(results), dtype=int)
            for k, f in enumerate(fronts):
                rank[f] = k

            def pick():
                a, b = self.rng.integers(len(pop), size=2)
                if rank[a] != rank[b]:
                    return pop[a] if rank[a] < rank[b] else pop[b]
                cd = self._crowding([objs[a], objs[b]])
                return pop[a] if cd[0] >= cd[1] else pop[b]

            children, child_res = [], []
            while len(children) < self.pop_size:
                child = self.mutate(self.crossover_genomes(pick(), pick()))
                children.append(child)
                child_res.append(self.ev.evaluate(child["mask"], child["params"]))

            merged_pop = pop + children
            merged_res = results + child_res
            merged_objs = [self._objectives(r) for r in merged_res]
            fronts = self._non_dominated_fronts(merged_objs)
            selected = []                                  # indices into merged lists
            for f in fronts:
                if len(selected) + len(f) <= self.pop_size:
                    selected += f
                else:
                    cd = self._crowding([merged_objs[i] for i in f])
                    order = np.argsort(-cd, kind="stable")
                    need = self.pop_size - len(selected)
                    selected += [f[i] for i in order[:need]]
                    break
            pop = [merged_pop[i] for i in selected]
            results = [merged_res[i] for i in selected]

            front0 = self._non_dominated_fronts([self._objectives(r) for r in results])[0]
            self.log.append({
                "generation": gen + 1,
                "best_fitness": float(max(r["fitness"] for r in results)),
                "best_score": float(max(r["score_mean"] for r in results)),
                "mean_fitness": float(np.mean([r["fitness"] for r in results])),
                "front_size": int(len(front0)),
                "evaluations": self.ev.calls,
                "elapsed_s": round(self.ev.seconds, 1),
            })
            if self.ev.verbose:
                print(f"generation {gen + 1}: best fitness {self.log[-1]['best_fitness']:.4f} "
                      f"| best score {self.log[-1]['best_score']:.4f} "
                      f"| front {len(front0)} | evals {self.ev.calls}", flush=True)

        objs = [self._objectives(r) for r in results]
        front_idx = self._non_dominated_fronts(objs)[0]
        pareto = [results[i] for i in front_idx]
        champion = max(pareto, key=lambda r: (round(r["fitness"], 3), -r["n_features"]))
        champion_mask = None
        for g, r in zip(pop, results):
            if r is champion:
                champion_mask = np.asarray(g["mask"], dtype=bool)
                break
        return {"pareto": pareto, "champion": champion, "champion_mask": champion_mask,
                "population": results,
                "log": self.log, "calls": self.ev.calls, "seconds": self.ev.seconds,
                "history": self.ev.history}


class RandomSearchControl:
    """Control arm: the *same* evaluation budget, but genomes drawn uniformly at random.

    This is the honest baseline the project brief asks for: if the GA cannot beat a
    random search of equal cost, the evolutionary machinery is not earning its keep.
    """

    def __init__(self, evaluator: Evaluator, n_evals=40, seed=0, models=None, verbose=True):
        self.ev = evaluator
        self.n = n_evals
        self.rng = np.random.default_rng(seed + 991)
        self.models = list(models or core.SHIPPABLE_ZOO)
        self.verbose = verbose

    def run(self):
        switches = self.ev.switches
        fam_idx = np.array([i for i, s in enumerate(switches) if s.startswith("fam:")])
        results, log = [], []
        for k in range(self.n):
            mask = self.rng.random(len(switches)) < 0.75
            if not fam_idx.size or not mask[fam_idx].any():
                if fam_idx.size:
                    mask[int(self.rng.choice(fam_idx))] = True
            params = core.sample_params(self.rng, model=self.models[int(self.rng.integers(len(self.models)))])
            results.append(self.ev.evaluate(mask, params))
            if (k + 1) % 10 == 0:
                log.append({"call": k + 1,
                            "best_fitness": float(max(r["fitness"] for r in results)),
                            "mean_fitness": float(np.mean([r["fitness"] for r in results])),
                            "elapsed_s": round(self.ev.seconds, 1)})
                if self.verbose:
                    print(f"  random search {k + 1}/{self.n}: best {log[-1]['best_fitness']:.4f}", flush=True)
        best = max(results, key=lambda r: r["fitness"])
        best_mask = None
        for r in results:
            if r is best:
                best_mask = np.asarray(r.get("mask", []), dtype=bool) if "mask" in r else None
        return {"best": best, "best_mask": best_mask, "population": results, "log": log, "calls": self.ev.calls,
                "seconds": self.ev.seconds, "history": self.ev.history}
