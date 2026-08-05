"""
scripts/find_best_trial.py
===========================
Пробегает по всем best_metric.json в папке multirun-свипа и печатает
триал с наименьшим val_mae — вместе с путём до его best_model.pth,
чтобы не полагаться только на optimization_results.yaml от Optuna.

Запуск:
    python scripts/find_best_trial.py multirun/2026-07-06/12-30-00
"""

import argparse
import glob
import json
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dir", help="Папка свипа, напр. multirun/2026-07-06/12-30-00")
    args = parser.parse_args()

    pattern = os.path.join(args.sweep_dir, "**", "best_metric.json")
    paths = sorted(glob.glob(pattern, recursive=True))

    if not paths:
        print(f"Не найдено best_metric.json в {args.sweep_dir}")
        return

    results = []
    for p in paths:
        with open(p) as f:
            metrics = json.load(f)
        trial_dir = os.path.dirname(p)
        results.append((metrics["best_val_mae"], trial_dir, metrics))

    results.sort(key=lambda r: r[0])

    print(f"{'val_mae':>10}  {'trial_dir':<50}  params")
    print("-" * 100)
    for val_mae, trial_dir, metrics in results:
        params = {k: v for k, v in metrics.items() if k != "best_val_mae"}
        print(f"{val_mae:>10.3f}  {trial_dir:<50}  {params}")

    best_val_mae, best_dir, best_params = results[0]
    print(f"\nЛучший триал: {best_dir}")
    print(f"  val_mae = {best_val_mae:.3f}")
    print(f"  params  = {best_params}")
    print(f"  checkpoint: {os.path.join(best_dir, 'best_model.pth')}")


if __name__ == "__main__":
    main()
