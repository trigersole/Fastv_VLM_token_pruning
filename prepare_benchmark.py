"""Prepare a reproducible DriveBench MCQ or DVBench video manifest (no GPU)."""
import argparse
import json
from pathlib import Path

from driving_data import (read_annotations, drivebench_samples, dvbench_samples,
                          select_groups, validate_samples, sha256_file)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', choices=['drivebench', 'dvbench'], required=True)
    ap.add_argument('--annotations', type=Path)
    ap.add_argument('--download-drivebench', action='store_true',
                    help='Download official clean annotations only; images are separate.')
    ap.add_argument('--media-root', type=Path, required=True,
                    help='Parent of data/ for DriveBench, or Cropped_Videos for DVBench.')
    ap.add_argument('--limit', type=int, default=50, help='Number of groups; 0=all. DVBench permutations stay together.')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if args.download_drivebench:
        if args.dataset != 'drivebench' or args.annotations:
            ap.error('--download-drivebench requires drivebench and no --annotations.')
        from huggingface_hub import hf_hub_download
        args.annotations = Path(hf_hub_download('drive-bench/arena', 'drivebench-test.json', repo_type='dataset'))
    if args.annotations is None or args.limit < 0:
        ap.error('Supply --annotations (or --download-drivebench), and limit >= 0.')
    if args.output.exists():
        ap.error('Output exists; choose a new manifest filename to preserve the selected subset.')
    rows = read_annotations(args.annotations)
    convert = drivebench_samples if args.dataset == 'drivebench' else dvbench_samples
    samples, excluded = convert(rows)
    selected = select_groups(samples, args.limit, args.seed)
    # Missing media is a preparation error, never silently excluded from accuracy.
    validate_samples(selected, args.media_root)
    manifest = dict(schema_version=1, dataset=args.dataset,
                    annotations_sha256=sha256_file(args.annotations),
                    media_root=str(args.media_root.resolve()),
                    seed=args.seed, limit_groups=args.limit, excluded_non_mcq_rows=excluded,
                    available_groups=len({s['group_id'] for s in samples}),
                    selected_groups=len({s['group_id'] for s in selected}),
                    samples=selected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    print(f'Saved {len(selected)} questions in {manifest["selected_groups"]} complete groups: {args.output}')
    print(f'Excluded {excluded} non-MCQ rows. This is a subset evaluation, not the full official leaderboard.')


if __name__ == '__main__':
    main()
