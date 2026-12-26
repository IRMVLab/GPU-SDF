"""Score the released Replica meshes with the unchanged evals/replica_eval/evaluate.py.

evaluate.py looks for <runs>/replica_<N>/<time>/plots/*_<epoch>.ply: the released
meshes are linked into that layout, then culled and scored by the authors' scripts.
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

# Table I of the paper, "Ours", Replica (cm, cm, cm, %), with the tolerance of this demo
PAPER = {"Acc": (2.6, 0.2), "Comp": (2.5, 0.2), "Chamfer": (2.5, 0.2), "F-score": (92.4, 1.0)}
COLUMNS = ["Acc", "Comp", "Chamfer", "Prec", "Recall", "F-score", "N-acc", "N-comp", "N-avg"]


def read_scores(path):
    """evaluate.py writes the header line and the values of each scene on separate lines."""
    scores = {}
    scene = None
    with open(path, newline="") as handle:
        for row in csv.reader(handle):
            if len(row) > 2 and row[1].endswith(".ply"):
                scene = row[0]
            elif scene and len(row) == len(COLUMNS):
                scores[scene] = dict(zip(COLUMNS, map(float, row)))
                scene = None
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    runs = args.out / "runs"
    for number in range(1, 9):
        plots = runs / f"replica_{number}" / "released" / "plots"
        plots.mkdir(parents=True, exist_ok=True)
        link = plots / "mesh_0.ply"
        if not link.exists():
            link.symlink_to((args.data / "meshes" / f"scan{number}.ply").resolve())

    evaluation = args.out / "evaluation"
    command = [sys.executable, "evaluate.py", "--root_dir", str(runs), "--exp_name", "replica",
               "--data_dir", str(args.data / "Replica"), "--out_dir", str(evaluation)]
    subprocess.run(command, cwd=args.repo / "evals" / "replica_eval", check=True)

    scores = read_scores(evaluation / "replica.csv")
    print("scene    " + " ".join(f"{name:>8}" for name in COLUMNS))
    for scene, values in scores.items():
        print(f"{scene:8} " + " ".join(f"{values[name]:8.3f}" for name in COLUMNS))
    if len(scores) != 8:
        print(f"[score] only {len(scores)} of 8 scenes were scored")
        return 1
    mean = {name: sum(s[name] for s in scores.values()) / 8 for name in COLUMNS}
    print("mean     " + " ".join(f"{mean[name]:8.3f}" for name in COLUMNS))
    good = True
    for name, (value, tolerance) in PAPER.items():
        close = abs(mean[name] - value) <= tolerance
        good = good and close
        print(f"[score] {name}: {mean[name]:.3f}, paper {value} +- {tolerance}: {'ok' if close else 'DIFFERENT'}")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
