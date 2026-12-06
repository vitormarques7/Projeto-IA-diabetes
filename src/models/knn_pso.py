"""PSO sobre posições contínuas que representam configurações discretas do KNN."""

from itertools import product

import numpy as np


def particle_swarm(
    candidates, fitness, *, seed=0, particles=8, rounds=4,
    inertia=0.7, cognitive=1.5, social=1.5,
):
    """Avalia a rodada inicial e atualiza posições com os melhores pbest e gbest."""
    names = tuple(candidates[0])
    axes = [tuple(dict.fromkeys(params[name] for params in candidates)) for name in names]
    indices = {tuple(params[name] for name in names): i for i, params in enumerate(candidates)}
    if set(indices) != set(product(*axes)) or len(indices) != len(candidates):
        raise ValueError("O PSO requer uma grade cartesiana sem configurações duplicadas")
    sizes = np.array([len(axis) for axis in axes])
    rng = np.random.default_rng(seed)
    positions = rng.random((particles, len(names)))
    velocities = np.zeros_like(positions)
    personal_positions = positions.copy()
    personal_indices = [None] * particles
    evaluated = {}
    convergence = []

    def quality(index):
        return float(np.mean(evaluated[index])), -index

    for round_index in range(rounds):
        for particle, position in enumerate(positions):
            bins = np.minimum((position * sizes).astype(int), sizes - 1)
            parameters = tuple(axis[bin_index] for axis, bin_index in zip(axes, bins))
            index = indices[parameters]
            if index not in evaluated:
                evaluated[index] = tuple(fitness(candidates[index]))
            previous = personal_indices[particle]
            if previous is None or quality(index) > quality(previous):
                personal_positions[particle] = position
                personal_indices[particle] = index
        best_particle = max(range(particles), key=lambda p: quality(personal_indices[p]))
        best_index = personal_indices[best_particle]
        convergence.append({
            "rodada": round_index + 1,
            "melhor_auc": quality(best_index)[0],
            "melhor_indice": best_index,
            "configuracoes_unicas": len(evaluated),
        })
        if round_index + 1 < rounds:
            velocities = (
                inertia * velocities
                + cognitive * rng.random(positions.shape) * (personal_positions - positions)
                + social * rng.random(positions.shape) * (personal_positions[best_particle] - positions)
            )
            positions = np.clip(positions + velocities, 0, 1)

    return evaluated, tuple(convergence)
