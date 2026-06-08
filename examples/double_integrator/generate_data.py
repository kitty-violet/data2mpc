"""Generate a deterministic double-integrator dataset for Data2MPC."""

from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path

FIELDNAMES = [
    "episode",
    "t",
    "x_pos",
    "x_vel",
    "u_force",
    "y_pos",
    "y_vel",
    "r_pos",
    "r_vel",
]


def clamp(value: float, lower: float, upper: float) -> float:
    return min(max(value, lower), upper)


def reference_for_step(step: int, episode: int, rng: random.Random) -> float:
    """Return a deterministic piecewise-constant position reference."""
    segment = step // 40
    base_values = [-2.0, -0.75, 0.0, 1.25, 2.0]
    value = base_values[(segment + episode) % len(base_values)]
    return value + 0.1 * rng.choice([-1.0, 0.0, 1.0])


def generate_rows(
    *,
    episodes: int,
    steps: int,
    dt: float,
    seed: int,
    noise_std: float,
    input_limit: float,
) -> list[dict[str, float | int]]:
    rng = random.Random(seed)
    rows: list[dict[str, float | int]] = []

    for episode in range(episodes):
        pos = rng.uniform(-1.5, 1.5)
        vel = rng.uniform(-0.5, 0.5)

        for step in range(steps):
            t = step * dt
            ref_pos = reference_for_step(step, episode, rng)
            ref_vel = 0.0

            feedback = 0.65 * (ref_pos - pos) + 0.9 * (ref_vel - vel)
            excitation = 0.35 * math.sin(0.17 * step + 0.6 * episode)
            exploration = rng.gauss(0.0, 0.18)
            force = clamp(feedback + excitation + exploration, -input_limit, input_limit)

            y_pos = pos + rng.gauss(0.0, noise_std)
            y_vel = vel + rng.gauss(0.0, noise_std)

            rows.append(
                {
                    "episode": episode,
                    "t": round(t, 10),
                    "x_pos": pos,
                    "x_vel": vel,
                    "u_force": force,
                    "y_pos": y_pos,
                    "y_vel": y_vel,
                    "r_pos": ref_pos,
                    "r_vel": ref_vel,
                }
            )

            process_pos_noise = rng.gauss(0.0, noise_std * 0.1)
            process_vel_noise = rng.gauss(0.0, noise_std * 0.1)
            pos = pos + dt * vel + 0.5 * dt * dt * force + process_pos_noise
            vel = vel + dt * force + process_vel_noise

    return rows


def write_csv(rows: list[dict[str, float | int]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a synthetic double-integrator CSV dataset."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("examples/double_integrator/data.csv"),
        help="Output CSV path.",
    )
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument("--input-limit", type=float, default=2.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = generate_rows(
        episodes=args.episodes,
        steps=args.steps,
        dt=args.dt,
        seed=args.seed,
        noise_std=args.noise_std,
        input_limit=args.input_limit,
    )
    write_csv(rows, args.out)
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
