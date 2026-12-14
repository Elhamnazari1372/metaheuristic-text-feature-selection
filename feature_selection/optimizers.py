"""Stable fallback for equal-fitness populations in NiaPy GSA."""
import numpy as np
from niapy.algorithms.basic import GravitationalSearchAlgorithm


class StableGravitationalSearch(GravitationalSearchAlgorithm):
    """NiaPy GSA with a deterministic seeded restart on a flat objective.

    Wrapper objectives are discrete even when scores are continuous.
    Equal fitness values make the standard mass normalization undefined.
    On a plateau, resample agents and preserve the global best instead of
    computing a 0/0 mass. Non-flat iterations use the upstream algorithm.
    """

    def run_iteration(self, task, population, population_fitness,
                      best_x, best_fitness, **params):
        if np.ptp(population_fitness) > 1e-15:
            return super().run_iteration(task, population, population_fitness,
                                         best_x, best_fitness, **params)
        new_pop = self.rng.uniform(task.lower, task.upper, size=population.shape)
        new_pop[0] = best_x
        new_fitness = np.apply_along_axis(task.eval, 1, new_pop)
        best_x, best_fitness = self.get_best(new_pop, new_fitness, best_x, best_fitness)
        return new_pop, new_fitness, best_x, best_fitness, {"velocities": np.zeros_like(new_pop)}
