"""Rescore saved driving answers without model inference or modifying original files."""
import argparse
import json
from pathlib import Path

from mcq_scoring import SCORING_POLICY, parse_prediction, parse_strict_prediction


def read_snapshot(path):
    # Read once: preserve a consistent snapshot even if inference is still appending.
    data = path.read_bytes()
    lines = data.decode('utf-8').splitlines()
    rows, truncated_tail = [], False
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines)-1:
                truncated_tail = True
                break
            raise
        if not isinstance(row, dict):
            raise ValueError('Prediction records must be JSON objects.')
        rows.append(row)
    import hashlib
    return rows, truncated_tail, hashlib.sha256(data).hexdigest()


def rescore(results, manifest_path, output=None):
    # Import reporting only; no torch import, weights loading or generation.
    from benchmark_driving import write_summary
    from driving_data import sha256_file, validate_samples

    results, manifest_path = Path(results), Path(manifest_path)
    output = Path(output) if output else results.with_name(results.name + '_rescored')
    if output.exists():
        raise FileExistsError(f'Rescored output exists; use --output with a new directory: {output}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('schema_version') != 1:
        raise ValueError('Unsupported manifest schema.')
    samples = manifest['samples']
    validate_samples(samples)  # Re-scoring needs no media bytes or GPU.
    expected = {s['id']: s for s in samples}
    original_run = results/'run.json'
    run = json.loads(original_run.read_text(encoding='utf-8')) if original_run.exists() else None
    manifest_hash = sha256_file(manifest_path)
    if run and run.get('manifest_sha256') and run['manifest_sha256'] != manifest_hash:
        raise ValueError('Manifest hash differs from the original benchmark; cannot rescore.')
    rows, truncated, predictions_hash = read_snapshot(results/'predictions.jsonl')
    if not rows:
        raise ValueError('No completed prediction records to rescore.')
    if run is not None:
        names = ['baseline'] + [f'fastv_r{r:g}' for r in run['settings']['ratios']]
    else:
        names = list(dict.fromkeys(r['name'] for r in rows))
    seen, rescored = set(), []
    for row in rows:
        key = (row['id'], row['name'])
        if key in seen or row['id'] not in expected or row['name'] not in names:
            raise ValueError(f'Duplicate/unexpected sample or configuration: {key}')
        seen.add(key)
        sample = expected[row['id']]
        if row['ground_truth'] != sample['answer'] or row['choices'] != sample['choices']:
            raise ValueError(f'Saved choices/reference differ from manifest for {row["id"]}')
        prediction = parse_prediction(row['answer'], sample['choices'])
        strict = parse_strict_prediction(row['answer'], sample['choices'])
        rescored.append(dict(row, previous_prediction=row.get('prediction'),
                             previous_correct=row.get('correct'), prediction=prediction,
                             correct=prediction == sample['answer'],
                             strict_format_prediction=strict,
                             strict_format_correct=strict == sample['answer'],
                             scoring_policy=SCORING_POLICY))
    output.mkdir(parents=True, exist_ok=False)
    with (output/'predictions.jsonl').open('w', encoding='utf-8') as f:
        for row in rescored:
            f.write(json.dumps(row)+'\n')
    if run:
        (output/'original_run.json').write_text(json.dumps(run, indent=2)+'\n', encoding='utf-8')
    scores = write_summary(output, rescored, names, len(samples))
    summary_path = output/'summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    summary['metrics'] = 'Explicit leading-option-label accuracy; original model outputs and timings unchanged.'
    summary['scoring_policy'] = SCORING_POLICY
    summary['configuration_names_inferred'] = run is None
    summary['truncated_final_record_skipped'] = truncated
    for name, score in summary['results'].items():
        selected = [r for r in rescored if r['name'] == name]
        score['strict_letter_only_compliance_rate'] = sum(r['strict_format_prediction'] is not None for r in selected)/len(selected)
        score['strict_letter_only_accuracy'] = sum(r['strict_format_correct'] for r in selected)/len(selected)
    summary_path.write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    receipt = dict(scoring_policy=SCORING_POLICY, source_predictions_sha256=predictions_hash,
                   manifest_sha256=manifest_hash, completed_records=len(rescored),
                   truncated_final_record_skipped=truncated,
                   parser_sha256=sha256_file(Path(__file__).with_name('mcq_scoring.py')),
                   inference_rerun=False, timing_values_modified=False,
                   original_results_modified=False)
    (output/'rescore.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
    print(f'Saved corrected summaries to {output.resolve()}')
    print('Complete run:', summary['complete'])
    if truncated:
        print('Skipped one incomplete final JSONL append; completed records were retained.')
    for name, score in scores.items():
        print(f'{name}: {score["n"]}/{len(samples)} questions, accuracy={score["accuracy"]:.2%}, invalid={score["invalid_answers"]}')
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    rescore(args.results, args.manifest, args.output)


if __name__ == '__main__':
    main()

