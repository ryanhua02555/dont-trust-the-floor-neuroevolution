"""Train a Neuroevolution AI agent to beat all 5 levels of Don't Trust The Floor."""

import argparse
import os
import time
from typing import Dict, List, Tuple

from game_env import TrollPlatformerEnv
from neuroevolution import (
    Genome,
    NeuralNetwork,
    NeuroevolutionPopulation,
    save_genome,
    save_multi_brains,
)


MAX_STEPS_PER_LEVEL = 340
STALL_LIMIT = 45


def eval_level(net: NeuralNetwork, level_idx: int) -> Tuple[float, bool, int]:
    """Run one level episode. Returns (score, cleared, steps)."""
    env = TrollPlatformerEnv(start_level=level_idx)
    max_x = env.player.x
    min_x = env.player.x
    wrapped = False
    best_post_wrap_dist = 999.0
    landed_safe_lip = False

    last_x = env.player.x
    last_y = env.player.y
    stall = 0

    for _ in range(MAX_STEPS_PER_LEVEL):
        obs = env.get_observation()
        left, right, jump, _ = net.decide(obs)
        prev_x = env.player.x
        died, cleared = env.step(left, right, jump)

        if level_idx == 3 and prev_x < 100 and env.player.x > 600:
            wrapped = True
        if level_idx == 4 and env.player.on_ground and 266.0 <= env.player.x <= 292.0 and env.player.y < 275.0:
            landed_safe_lip = True

        if env.player.x > max_x:
            max_x = env.player.x
        if env.player.x < min_x and not wrapped:
            min_x = env.player.x

        if wrapped:
            dist = abs(env.player.x - env.goal.x)
            if dist < best_post_wrap_dist:
                best_post_wrap_dist = dist

        if abs(env.player.x - last_x) < 0.8 and abs(env.player.y - last_y) < 0.8:
            stall += 1
        else:
            stall = 0
            last_x = env.player.x
            last_y = env.player.y

        if cleared:
            return 1000.0 + (MAX_STEPS_PER_LEVEL - env.steps) * 0.1, True, env.steps
        if died or stall >= STALL_LIMIT:
            break

    if level_idx == 3:
        if wrapped:
            return 550.0 + max(0.0, 200.0 - best_post_wrap_dist), False, env.steps
        left_progress = max(0.0, 46.0 - min_x) * 6.0
        right_exploration = max(0.0, max_x - 46.0) * 0.15
        return min(500.0, left_progress + right_exploration), False, env.steps

    progress = max(0.0, max_x - 46.0)
    if level_idx == 0 and env.flag_moved:
        progress += 60.0
    if level_idx == 4 and landed_safe_lip:
        progress += 140.0
    return min(700.0, progress), False, env.steps


def evaluate_all_levels(net: NeuralNetwork) -> Tuple[float, int, Dict[str, float]]:
    """Evaluate a neural network across all 5 levels."""
    total_fitness = 0.0
    cleared_count = 0
    details: Dict[str, float] = {}

    for lvl in range(TrollPlatformerEnv.NUM_LEVELS):
        score, cleared, steps = eval_level(net, lvl)
        total_fitness += score
        if cleared:
            cleared_count += 1
        details[f"L{lvl + 1}_score"] = round(score, 1)
        details[f"L{lvl + 1}_cleared"] = 1.0 if cleared else 0.0
        details[f"L{lvl + 1}_steps"] = float(steps)

    total_fitness += cleared_count * 1000.0
    return total_fitness, cleared_count, details


def train(
    generations: int = 120,
    pop_size: int = 120,
    seed: int = 42,
    save_path: str = "best_genome.json",
    stop_when_all_cleared: bool = True,
) -> NeuroevolutionPopulation:
    pop = NeuroevolutionPopulation(
        layer_sizes=[17, 16, 3],
        pop_size=pop_size,
        elite_count=8,
        mutation_rate=0.14,
        mutation_sigma=0.25,
        crossover_rate=0.35,
        tournament_size=4,
        seed=seed,
    )
    task_keys = [f"L{i + 1}_score" for i in range(TrollPlatformerEnv.NUM_LEVELS)]

    t0 = time.time()
    all_cleared_extra_gens = 0

    for gen in range(generations):
        gen_best = pop.evaluate(evaluate_all_levels)
        best = pop.best_ever or gen_best
        cleared_flags = "".join(
            str(i + 1) if best.details.get(f"L{i + 1}_cleared", 0.0) > 0.5 else "-"
            for i in range(TrollPlatformerEnv.NUM_LEVELS)
        )
        elapsed = time.time() - t0
        print(
            f"Gen {gen:03d} | Best Fitness: {best.fitness:7.1f} | "
            f"Cleared: {best.levels_cleared}/5 [{cleared_flags}] | "
            f"Stag: {pop.stagnation_gens:02d} | {elapsed:.1f}s"
        )

        if best.levels_cleared == TrollPlatformerEnv.NUM_LEVELS:
            save_genome(best, save_path)
            if stop_when_all_cleared:
                all_cleared_extra_gens += 1
                if all_cleared_extra_gens >= 3:
                    print(f"\nAll 5 levels cleared! Saved best genome to {save_path}")
                    break

        pop.step_generation(task_keys=task_keys)

    if pop.best_ever is not None:
        save_genome(pop.best_ever, save_path)
        print(f"Final best genome saved to {save_path} (cleared {pop.best_ever.levels_cleared}/5).")
    return pop


def train_specialists(
    max_gens_per_level: int = 50,
    pop_size: int = 90,
    seed: int = 42,
    save_path: str = "best_brains.json",
) -> List[Genome]:
    """Evolve a dedicated Neuroevolution brain for each of the 5 levels."""
    t0 = time.time()
    brains: List[Genome] = []
    for lvl in range(TrollPlatformerEnv.NUM_LEVELS):
        pop = NeuroevolutionPopulation(
            layer_sizes=[17, 10, 3],
            pop_size=pop_size,
            elite_count=6,
            mutation_rate=0.20,
            mutation_sigma=0.30,
            crossover_rate=0.35,
            tournament_size=4,
            seed=seed + lvl * 17,
        )

        def eval_single(net: NeuralNetwork, target_lvl: int = lvl) -> Tuple[float, int, Dict[str, float]]:
            score, cleared, steps = eval_level(net, target_lvl)
            return score, (1 if cleared else 0), {"steps": float(steps)}

        for gen in range(max_gens_per_level):
            gen_best = pop.evaluate(eval_single)
            best = pop.best_ever or gen_best
            if best.levels_cleared == 1:
                steps = int(best.details.get("steps", 0))
                print(
                    f"Level {lvl + 1}/5 CLEARED at Gen {gen:02d} | "
                    f"Fitness: {best.fitness:.1f} | Steps: {steps} | {time.time() - t0:.1f}s"
                )
                brains.append(best.clone())
                break
            if gen % 10 == 0:
                print(
                    f"Level {lvl + 1}/5 | Gen {gen:02d} | "
                    f"Best Fitness: {best.fitness:.1f} | {time.time() - t0:.1f}s"
                )
            pop.step_generation()
        else:
            best = pop.best_ever or pop.population[0]
            print(f"Level {lvl + 1}/5 did not clear within {max_gens_per_level} gens (best={best.fitness:.1f})")
            brains.append(best.clone())

    save_multi_brains(brains, save_path)
    cleared_total = sum(b.levels_cleared for b in brains)
    print(f"\nSaved {len(brains)} evolved brains to {save_path} ({cleared_total}/5 levels cleared).")
    return brains


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Neuroevolution AI for Don't Trust The Floor")
    parser.add_argument("--mode", choices=["specialist", "generalist"], default="specialist", help="Evolution mode")
    parser.add_argument("--generations", type=int, default=60, help="Max generations (per level or total)")
    parser.add_argument("--pop-size", type=int, default=100, help="Population size per generation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out", type=str, default="", help="Output JSON path")
    parser.add_argument("--no-early-stop", action="store_true", help="Keep optimizing after 5/5 clear")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    if args.mode == "specialist":
        out_path = args.out or "best_brains.json"
        if not os.path.isabs(out_path):
            out_path = os.path.join(base_dir, out_path)
        train_specialists(
            max_gens_per_level=args.generations,
            pop_size=args.pop_size,
            seed=args.seed,
            save_path=out_path,
        )
    else:
        out_path = args.out or "best_genome.json"
        if not os.path.isabs(out_path):
            out_path = os.path.join(base_dir, out_path)
        train(
            generations=args.generations,
            pop_size=args.pop_size,
            seed=args.seed,
            save_path=out_path,
            stop_when_all_cleared=not args.no_early_stop,
        )


if __name__ == "__main__":
    main()
