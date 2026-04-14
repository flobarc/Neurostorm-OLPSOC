import argparse
from pathlib import Path
from collections import Counter

import pandas as pd
import torch


def resolve_run_dir(img_root: Path, row: pd.Series):
    subject_id = str(row["subject_id"])
    run_id = str(row["run"])
    run_file = str(row["run_file"])
    run_stem = Path(run_file).stem

    candidates = [
        img_root / run_stem,
        img_root / f"{subject_id}_run{run_id}",
        img_root / f"{subject_id}_run{run_id}_4D",
        img_root / subject_id / run_stem,
        img_root / subject_id / f"run{run_id}",
        img_root / subject_id,
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def frame_count(run_dir: Path):
    return len(list(run_dir.glob("frame_*.pt")))


def tensor_stats(t: torch.Tensor):
    x = t.float()
    zero_frac = float((x == 0).float().mean().item())
    return {
        "shape": tuple(x.shape),
        "min": float(x.min().item()),
        "max": float(x.max().item()),
        "mean": float(x.mean().item()),
        "std": float(x.std().item()),
        "zero_frac": zero_frac,
        "has_nan": bool(torch.isnan(x).any().item()),
        "has_neg": bool((x < 0).any().item()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", required=True, help="Root processed path containing img/")
    parser.add_argument("--csv_path", required=True)
    parser.add_argument("--csv_sep", default=";")
    parser.add_argument("--num_examples", type=int, default=8)
    args = parser.parse_args()

    image_root = Path(args.image_path)
    img_root = image_root / "img" if (image_root / "img").is_dir() else image_root
    if not img_root.is_dir():
        raise ValueError(f"Expected processed run folders under {image_root}")

    df = pd.read_csv(args.csv_path, sep=args.csv_sep)
    required = {"subject_id", "run", "run_file", "start_pt_frame", "window_length_pt", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    print(f"CSV rows: {len(df)}")
    print(f"Unique subjects: {df['subject_id'].nunique()}")
    print(f"Unique labels: {dict(Counter(df['label'].astype(int).tolist()))}")

    resolved = []
    missing_rows = []
    invalid_window_rows = []
    run_counts = []

    for idx, row in df.iterrows():
        run_dir = resolve_run_dir(img_root, row)
        if run_dir is None:
            missing_rows.append(idx)
            continue
        n_frames = frame_count(run_dir)
        run_counts.append(n_frames)
        start = int(row["start_pt_frame"])
        length = int(row["window_length_pt"])
        if start < 0 or start + length > n_frames:
            invalid_window_rows.append((idx, str(run_dir.name), start, length, n_frames))
        resolved.append((idx, row, run_dir, n_frames))

    print(f"Resolved rows: {len(resolved)} / {len(df)}")
    print(f"Missing run dirs: {len(missing_rows)}")
    if run_counts:
        print(
            f"Frame counts across resolved runs: min={min(run_counts)}, "
            f"max={max(run_counts)}, unique_counts={sorted(set(run_counts))[:10]}"
        )
    print(f"Invalid windows: {len(invalid_window_rows)}")
    if invalid_window_rows[:10]:
        print("First invalid windows:")
        for item in invalid_window_rows[:10]:
            print(item)

    print("\nExample tensor stats:")
    for idx, row, run_dir, n_frames in resolved[: args.num_examples]:
        start = int(row["start_pt_frame"])
        length = int(row["window_length_pt"])
        first_frame = torch.load(run_dir / f"frame_{start}.pt", map_location="cpu")
        last_frame = torch.load(run_dir / f"frame_{start + length - 1}.pt", map_location="cpu")
        print(
            {
                "csv_row": idx,
                "run_dir": run_dir.name,
                "label": int(row["label"]),
                "start": start,
                "length": length,
                "n_frames": n_frames,
                "first": tensor_stats(first_frame),
                "last": tensor_stats(last_frame),
            }
        )


if __name__ == "__main__":
    main()
