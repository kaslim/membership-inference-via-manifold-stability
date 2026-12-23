import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from audioldm import load_audioldm
from manifold_stability import SPLIT_SEED, TIMES, VIEWS, measure_batch, roc_metrics, score_tracks

ROOT = Path(__file__).resolve().parent
DEFAULT_SEED = 5


def arguments():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, help="One .ckpt file (auto if only one in models/)")
    parser.add_argument("--audio-dir", type=Path, default=ROOT / "data" / "fma_large",
                        help="Extracted FMA Large directory")
    parser.add_argument("--labels", type=Path, default=ROOT / "data" / "labels.csv",
                        help="CSV with track_id and binary label columns")
    parser.add_argument("--label-column", default="v1", help="Label column for this checkpoint")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Stratified sampling seed")
    parser.add_argument("--per-class", type=int, default=500, help="Tracks per label (minimum 120)")
    parser.add_argument("--batch-size", type=int, default=8, help="Inference batch size")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="Use CUDA if available, otherwise CPU")
    parser.add_argument("--output-dir", type=Path, help="Directory for metrics.json and scores.csv")
    parser.add_argument("--check", action="store_true",
                        help="Check the draw and run only the first batch without writing results")
    args = parser.parse_args()
    if args.seed < 0 or args.batch_size < 1 or args.per_class < 120:
        parser.error("Use --seed >= 0, --batch-size >= 1 and --per-class >= 120.")
    if args.checkpoint is None:
        paths = sorted(p for p in (ROOT / "models").glob("*.ckpt") if p.is_file())
        if len(paths) != 1:
            parser.error("Place one FMA .ckpt in models/ or use --checkpoint PATH.")
        args.checkpoint = paths[0]
    if not args.checkpoint.is_file() or not args.labels.is_file():
        parser.error("Checkpoint or label CSV not found. Check --checkpoint and --labels.")
    if not args.audio_dir.is_dir():
        parser.error("Extract fma_large.zip under data/ or set --audio-dir to fma_large.")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Check your PyTorch install or use --device cpu.")
    return args


def read_labels(path, column):
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as src:
        rows = csv.DictReader(src)
        if not {"track_id", column}.issubset(rows.fieldnames or ()) or column == "track_id":
            raise ValueError(f"Expected track_id and {column!r} in {path}")
        for row in rows:
            key = int(row["track_id"])
            value = int(row[column])
            if key in records or not 0 < key <= 999999 or value not in (0, 1):
                raise ValueError(f"Invalid or duplicate entry at CSV line {rows.line_num}")
            records[key] = value
    ids = np.array(sorted(records), dtype="<i8")
    labels = np.array([records[i] for i in ids], dtype=bool)
    return ids, labels


def read_audio(root, key):
    path = root / f"{key // 1000:03d}" / f"{key:06d}.mp3"
    if not path.is_file():
        raise FileNotFoundError(f"Missing track {path}. Check the FMA Large extraction.")
    try:
        data, rate = sf.read(path, dtype="float32", always_2d=True)
        wav = data[:, 0].copy()
        if len(wav) < 101 or not np.isfinite(wav).all():
            raise ValueError("Invalid first channel")
    except (RuntimeError, ValueError):
        import torchaudio
        try:
            data, rate = torchaudio.load(str(path))
            wav = data[0].contiguous().numpy()
        except (RuntimeError, ValueError, OSError) as exc:
            raise ValueError("decode_error") from exc
    if len(wav) < 101 or not np.isfinite(wav).all() or rate <= 0:
        raise ValueError("invalid_audio")
    if np.ptp(wav) < 1e-7:
        raise ValueError("silent_first_channel")
    return wav, rate


def select_tracks(args, pool):
    ids, y = read_labels(args.labels, args.label_column)
    order = np.random.default_rng(args.seed).permutation(len(ids))
    selected, exclusions = [], []

    def check(idx):
        try:
            read_audio(args.audio_dir, ids[idx])
        except ValueError as error:
            return str(error)
        return None

    for label in (True, False):
        candidates = order[y[order] == label]
        cursor = 0
        required = args.per_class
        while required:
            batch = candidates[cursor:cursor + required]
            if len(batch) < required:
                raise ValueError(f"Not enough eligible tracks with label {int(label)}.")
            cursor += len(batch)
            for i, problem in zip(batch, pool.map(check, batch)):
                if problem is None:
                    selected.append(i)
                    required -= 1
                else:
                    exclusions.append({"track_id": f"{ids[i]:06d}", "reason": problem})
    selected.sort()
    return ids[selected], y[selected], exclusions


def save(args, ids, labels, excluded, step, scores, fold, metrics):
    out = args.output_dir or (ROOT / "results" / f"{args.checkpoint.stem}_seed{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "method": "Manifold Stability", "checkpoint": args.checkpoint.name, "global_step": step,
        "label_source": args.labels.name, "label_column": args.label_column,
        "label_sha256": hashlib.sha256(args.labels.read_bytes()).hexdigest(),
        "sampling_seed": args.seed, "per_class": args.per_class, "exclusions": excluded,
        "sample_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
        "split_seed": SPLIT_SEED, "noise_bases": [s for _, s in VIEWS], "times": TIMES,
        "device": args.device, "batch_size": args.batch_size, "torch": torch.__version__,
        "rate_unit": "fraction", "interpolation": False, **metrics
    }
    with (out / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["track_id", "label", "test_fold", "score"])
        for key, y, idx, val in zip(ids, labels, fold, scores):
            writer.writerow([f"{key:06d}", int(y), int(idx), float(val)])
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                      encoding="utf-8")
    print(f"Results: {out}")


def main():
    args = arguments()
    if args.device == "cuda":
        torch.set_num_threads(1)
    torch.manual_seed(0)
    print(f"Manifold Stability | {args.checkpoint.name} | {args.device} | "
          f"column={args.label_column} | sample seed={args.seed}", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        ids, labels, excluded = select_tracks(args, pool)
        print(f"Selected {labels.sum()} positive and {(~labels).sum()} negative tracks. "
              f"Skipped {len(excluded)} invalid tracks. Loading AudioLDM...", flush=True)
        model, encoder, step = load_audioldm(args.checkpoint, args.device)
        values = []
        for start in range(0, len(ids), args.batch_size):
            keys = ids[start:start + args.batch_size]
            batch = list(pool.map(lambda i: read_audio(args.audio_dir, i), keys))
            values.append(measure_batch(batch, start, model, encoder, args.device))
            if args.check:
                print(f"OK: step={step}, {len(keys)} tracks, {len(TIMES)} responses per track.")
                return
            end = start + len(keys)
            if end == len(ids) or (start // args.batch_size) % 8 == 0:
                print(f"Measured {end}/{len(ids)}", flush=True)
    scores, fold = score_tracks(np.concatenate(values), labels)
    metrics = roc_metrics(labels, scores)
    print(f"ROC AUC = {metrics['auc']:.6f}")
    for r in metrics["roc"]:
        print(f"TPR @ {r['target_fpr'] * 100:g}% FPR = {r['tpr']:.2%} "
              f"(actual FPR {r['actual_fpr']:.2%})")
    save(args, ids, labels, excluded, step, scores, fold, metrics)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error))
