"""Zero-dependency Neuroevolution (MLP + Genetic Algorithm) engine in pure Python."""

from dataclasses import dataclass, field
import json
import math
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple


class NeuralNetwork:
    """Feedforward neural network evolved via neuroevolution."""

    def __init__(self, layer_sizes: Sequence[int], weights: Optional[List[float]] = None) -> None:
        self.layer_sizes = list(layer_sizes)
        self.num_weights = self.count_weights(self.layer_sizes)
        if weights is not None:
            if len(weights) != self.num_weights:
                raise ValueError(f"Expected {self.num_weights} weights, got {len(weights)}")
            self.weights = list(weights)
        else:
            self.weights = self._init_xavier_weights()

    @staticmethod
    def count_weights(layer_sizes: Sequence[int]) -> int:
        total = 0
        for i in range(len(layer_sizes) - 1):
            in_dim, out_dim = layer_sizes[i], layer_sizes[i + 1]
            total += in_dim * out_dim + out_dim
        return total

    def _init_xavier_weights(self) -> List[float]:
        w: List[float] = []
        for i in range(len(self.layer_sizes) - 1):
            in_dim, out_dim = self.layer_sizes[i], self.layer_sizes[i + 1]
            scale = math.sqrt(2.0 / (in_dim + out_dim))
            for _ in range(in_dim * out_dim):
                w.append(random.gauss(0.0, scale))
            for _ in range(out_dim):
                w.append(random.gauss(0.0, 0.1))
        return w

    def forward(self, inputs: Sequence[float]) -> List[float]:
        """Compute network output in [-1, 1] for each output neuron."""
        act = list(inputs)
        idx = 0
        weights = self.weights
        tanh = math.tanh
        for layer_idx in range(len(self.layer_sizes) - 1):
            in_dim = self.layer_sizes[layer_idx]
            out_dim = self.layer_sizes[layer_idx + 1]
            b_start = idx + in_dim * out_dim
            nxt: List[float] = []
            for o in range(out_dim):
                s = weights[b_start + o]
                base = idx + o * in_dim
                for k in range(in_dim):
                    s += act[k] * weights[base + k]
                if s > 20.0:
                    s = 20.0
                elif s < -20.0:
                    s = -20.0
                nxt.append(tanh(s))
            idx = b_start + out_dim
            act = nxt
        return act

    def decide(self, inputs: Sequence[float]) -> Tuple[bool, bool, bool, List[float]]:
        """Return (left, right, jump, raw_outputs)."""
        out = self.forward(inputs)
        left = out[0] > 0.0
        right = out[1] > 0.0
        jump = out[2] > 0.0
        return left, right, jump, out


@dataclass
class Genome:
    layer_sizes: List[int]
    weights: List[float]
    fitness: float = 0.0
    levels_cleared: int = 0
    details: Dict[str, float] = field(default_factory=dict)

    def to_network(self) -> NeuralNetwork:
        return NeuralNetwork(self.layer_sizes, self.weights)

    def clone(self) -> "Genome":
        return Genome(
            layer_sizes=list(self.layer_sizes),
            weights=list(self.weights),
            fitness=self.fitness,
            levels_cleared=self.levels_cleared,
            details=dict(self.details),
        )


class NeuroevolutionPopulation:
    """Evolves a population of NeuralNetwork genomes using elitism, crossover, and mutation."""

    def __init__(
        self,
        layer_sizes: Sequence[int],
        pop_size: int = 120,
        elite_count: int = 8,
        mutation_rate: float = 0.14,
        mutation_sigma: float = 0.25,
        crossover_rate: float = 0.65,
        tournament_size: int = 4,
        seed: Optional[int] = None,
    ) -> None:
        if seed is not None:
            random.seed(seed)
        self.layer_sizes = list(layer_sizes)
        self.pop_size = pop_size
        self.elite_count = elite_count
        self.base_mutation_rate = mutation_rate
        self.base_mutation_sigma = mutation_sigma
        self.crossover_rate = crossover_rate
        self.tournament_size = tournament_size
        self.generation = 0
        self.best_ever: Optional[Genome] = None
        self.stagnation_gens = 0
        self.population: List[Genome] = [
            Genome(self.layer_sizes, NeuralNetwork(self.layer_sizes).weights)
            for _ in range(pop_size)
        ]

    def evaluate(self, eval_fn: Callable[[NeuralNetwork], Tuple[float, int, Dict[str, float]]]) -> Genome:
        """Evaluate every genome, update best_ever, and return generation's best."""
        for genome in self.population:
            net = genome.to_network()
            fitness, cleared, details = eval_fn(net)
            genome.fitness = fitness
            genome.levels_cleared = cleared
            genome.details = details

        self.population.sort(key=lambda g: g.fitness, reverse=True)
        gen_best = self.population[0]

        if self.best_ever is None or gen_best.fitness > self.best_ever.fitness + 1e-6:
            self.best_ever = gen_best.clone()
            self.stagnation_gens = 0
        else:
            self.stagnation_gens += 1

        return gen_best

    def _select_parent(self, task_keys: Optional[List[str]] = None) -> Genome:
        if task_keys:
            return self._select_parent_lexicase(task_keys)
        pool = random.sample(self.population, k=min(self.tournament_size, len(self.population)))
        return max(pool, key=lambda g: g.fitness)

    def _select_parent_lexicase(self, task_keys: List[str]) -> Genome:
        """Epsilon-Lexicase selection to preserve multi-level specialists and enable breakthroughs."""
        candidates = list(self.population)
        order = list(task_keys)
        random.shuffle(order)
        for key in order:
            if len(candidates) <= 1:
                break
            scores = [g.details.get(key, g.fitness) for g in candidates]
            best_score = max(scores)
            # Epsilon tolerance (5% of best or 25 pts) keeps near-ties alive for subsequent tasks
            eps = max(25.0, abs(best_score) * 0.05)
            candidates = [g for g, s in zip(candidates, scores) if s >= best_score - eps]
        return random.choice(candidates)

    def _crossover(self, p1: Genome, p2: Genome) -> List[float]:
        if random.random() > self.crossover_rate:
            return list(p1.weights)
        child_w: List[float] = []
        for w1, w2 in zip(p1.weights, p2.weights):
            r = random.random()
            if r < 0.45:
                child_w.append(w1)
            elif r < 0.90:
                child_w.append(w2)
            else:
                # Blend interpolation
                alpha = random.uniform(-0.2, 1.2)
                child_w.append(w1 + alpha * (w2 - w1))
        return child_w

    def _mutate(self, weights: List[float], rate: float, sigma: float) -> List[float]:
        for i in range(len(weights)):
            if random.random() < rate:
                r = random.random()
                if r < 0.80:
                    weights[i] += random.gauss(0.0, sigma)
                elif r < 0.95:
                    weights[i] += random.gauss(0.0, sigma * 2.5)
                else:
                    weights[i] = random.gauss(0.0, 1.0)
                if weights[i] > 8.0:
                    weights[i] = 8.0
                elif weights[i] < -8.0:
                    weights[i] = -8.0
        return weights

    def step_generation(self, task_keys: Optional[List[str]] = None) -> None:
        """Create the next generation from the evaluated population."""
        self.population.sort(key=lambda g: g.fitness, reverse=True)
        next_pop: List[Genome] = []
        seen_ids = set()

        # Always preserve best_ever and top overall elites
        if self.best_ever is not None:
            next_pop.append(self.best_ever.clone())
        for g in self.population:
            if len(next_pop) >= max(2, self.elite_count // 2):
                break
            if id(g) not in seen_ids:
                seen_ids.add(id(g))
                next_pop.append(g.clone())

        # Preserve top specialist per task so breakthroughs on hard levels aren't lost
        if task_keys:
            for key in task_keys:
                if len(next_pop) >= self.elite_count + len(task_keys):
                    break
                best_for_task = max(self.population, key=lambda g: g.details.get(key, -1e9))
                if id(best_for_task) not in seen_ids:
                    seen_ids.add(id(best_for_task))
                    next_pop.append(best_for_task.clone())

        # Boost exploration if fitness stagnates
        stagnant_factor = 1.0 + min(1.5, self.stagnation_gens * 0.12)
        eff_rate = min(0.42, self.base_mutation_rate * stagnant_factor)
        eff_sigma = min(0.65, self.base_mutation_sigma * stagnant_factor)

        # Inject a few fresh random individuals when stagnating
        immigrants = 5 if self.stagnation_gens >= 5 else 0
        for _ in range(immigrants):
            if len(next_pop) < self.pop_size:
                next_pop.append(Genome(self.layer_sizes, NeuralNetwork(self.layer_sizes).weights))

        while len(next_pop) < self.pop_size:
            p1 = self._select_parent(task_keys)
            if random.random() < self.crossover_rate:
                p2 = self._select_parent(task_keys)
                child_w = self._crossover(p1, p2)
            else:
                child_w = list(p1.weights)
            child_w = self._mutate(child_w, eff_rate, eff_sigma)
            next_pop.append(Genome(self.layer_sizes, child_w))

        self.population = next_pop
        self.generation += 1


def save_genome(genome: Genome, path: str) -> None:
    payload = {
        "layer_sizes": genome.layer_sizes,
        "weights": genome.weights,
        "fitness": genome.fitness,
        "levels_cleared": genome.levels_cleared,
        "details": genome.details,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_genome(path: str) -> Genome:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return Genome(
        layer_sizes=payload["layer_sizes"],
        weights=payload["weights"],
        fitness=payload.get("fitness", 0.0),
        levels_cleared=payload.get("levels_cleared", 0),
        details=payload.get("details", {}),
    )


def save_multi_brains(genomes: List[Genome], path: str) -> None:
    payload = {
        "brains": [
            {
                "level": idx + 1,
                "layer_sizes": g.layer_sizes,
                "weights": g.weights,
                "fitness": g.fitness,
                "levels_cleared": g.levels_cleared,
                "details": g.details,
            }
            for idx, g in enumerate(genomes)
        ]
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_multi_brains(path: str) -> List[Genome]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return [
        Genome(
            layer_sizes=b["layer_sizes"],
            weights=b["weights"],
            fitness=b.get("fitness", 0.0),
            levels_cleared=b.get("levels_cleared", 0),
            details=b.get("details", {}),
        )
        for b in payload["brains"]
    ]
