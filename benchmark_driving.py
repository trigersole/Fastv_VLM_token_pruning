"""Paired DriveBench/DVBench accuracy and CUDA latency evaluation on OneVision."""
import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import time
from pathlib import Path

from driving_data import (build_question, media_paths, parse_prediction,
                          sha256_file, summarize, validate_samples)

MODEL_ID = 'llava-hf/llava-onevision-qwen2-0.5b-ov-hf'


def sample_frame_indices(total, count):
    if total < 1 or count < 1:
        raise ValueError('Video and requested frame count must be nonempty.')
    count = min(total, count)
    if count == 1:
        return [total // 2]
    return [round(i * (total - 1) / (count - 1)) for i in range(count)]


def load_video(path, count, max_side):
    """Two sequential passes; robust to unreliable container frame counts."""
    try:
        import av
    except ImportError as exc:
        raise RuntimeError('Video requires requirements-benchmark.txt (PyAV).') from exc
    import numpy as np
    from PIL import Image
    with av.open(str(path)) as container:
        total = sum(1 for _ in container.decode(video=0))
    indices = sample_frame_indices(total, count)
    frames, selected = [], set(indices)
    with av.open(str(path)) as container:
        for i, frame in enumerate(container.decode(video=0)):
            if i in selected:
                image = frame.to_image().convert('RGB')
                image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                frames.append(np.asarray(image))
            if i >= indices[-1]:
                break
    if len(frames) != len(indices):
        raise RuntimeError(f'Video decoding changed between passes: {path}')
    return np.stack(frames), dict(frame_indices=indices, total_video_frames=total,
                                 sampled_frames=len(frames))


def prepare_inputs(sample, media_root, processor, model, args):
    import torch
    from PIL import Image
    question = build_question(sample, args.domain_knowledge)
    if 'video' in sample:
        video, details = load_video(media_paths(sample, media_root)[0], args.frames, args.max_image_side)
        content = [dict(type='video'), dict(type='text', text=question)]
        kwargs, visual_id = dict(videos=video), model.config.video_token_index
    else:
        content, images = [], []
        for item, path in zip(sample['images'], media_paths(sample, media_root)):
            with Image.open(path) as raw:
                image = raw.convert('RGB')
                image.thumbnail((args.max_image_side, args.max_image_side), Image.Resampling.LANCZOS)
            images.append(image)
            content.extend([dict(type='text', text=f'Camera: {item["camera"]}\n'), dict(type='image')])
        content.append(dict(type='text', text=question))
        kwargs, visual_id = dict(images=images), model.config.image_token_index
        details = dict(cameras=[i['camera'] for i in sample['images']])
    prompt = processor.apply_chat_template([dict(role='user', content=content)],
                                           add_generation_prompt=True, tokenize=False)
    inputs = processor(text=prompt, return_tensors='pt', **kwargs).to('cuda:0', torch.float16)
    ids = inputs['input_ids']
    if ids.shape[0] != 1 or not bool(inputs['attention_mask'].all()):
        raise RuntimeError('Expected one unpadded request.')
    n_visual = int((ids == visual_id).sum().item())
    if n_visual < 2:
        raise RuntimeError('Visual tokens were not expanded by the processor.')
    context = model.config.text_config.max_position_embeddings
    if ids.shape[1] + args.tokens > context:
        raise RuntimeError(f'Prompt + output exceeds context {context}; reduce --frames or --max-image-side.')
    details.update(input_tokens=ids.shape[1], visual_tokens=n_visual,
                   visual_token_id=visual_id, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
    return inputs, visual_id, details


def percentile(values, p):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p * len(ordered))-1)]


def make_summary(rows, names):
    results = {}
    baseline = {r['id']: r for r in rows if r['name'] == 'baseline'}
    for name in names:
        items = [r for r in rows if r['name'] == name]
        if not items:
            continue
        score = summarize(items)
        for key in ('model_s', 'ttft_s', 'end_to_end_s', 'preprocess_s'):
            values = [r[key] for r in items]
            score[key+'_mean'] = statistics.mean(values)
            score[key+'_p95_across_question_medians'] = percentile(values, 0.95)
        score['peak_torch_allocated_GiB'] = max(r['peak_torch_allocated_GiB'] for r in items)
        paired = [r for r in items if r['id'] in baseline]
        score['paired_n'] = len(paired)
        if paired:
            score['model_speedup_vs_baseline'] = sum(baseline[r['id']]['model_s'] for r in paired)/sum(r['model_s'] for r in paired)
            score['end_to_end_speedup_vs_baseline'] = sum(baseline[r['id']]['end_to_end_s'] for r in paired)/sum(r['end_to_end_s'] for r in paired)
            score['accuracy_change_pp'] = 100 * statistics.mean(int(r['correct']) - int(baseline[r['id']]['correct']) for r in paired)
            score['baseline_correct_now_wrong'] = sum(baseline[r['id']]['correct'] and not r['correct'] for r in paired)
        results[name] = score
    return results


def write_summary(output, rows, names, expected):
    scores = make_summary(rows, names)
    complete = all(sum(r['name'] == name for r in rows) == expected for name in names)
    report = dict(complete=complete, expected_questions_per_configuration=expected,
                  metrics='Strict option accuracy; all-permutations-correct group accuracy. Subset/custom prompt, not official leaderboard.',
                  results=scores)
    temporary = output / 'summary.tmp'
    temporary.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    temporary.replace(output / 'summary.json')
    columns = ['name', 'n', 'accuracy', 'group_accuracy', 'invalid_answers',
               'accuracy_change_pp', 'baseline_correct_now_wrong',
               'model_s_mean', 'ttft_s_mean', 'end_to_end_s_mean',
               'model_speedup_vs_baseline', 'end_to_end_speedup_vs_baseline',
               'peak_torch_allocated_GiB']
    with (output / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for name, score in scores.items():
            writer.writerow(dict(name=name, **{k: score.get(k) for k in columns if k != 'name'}))
    baseline = {r['id']: r for r in rows if r['name'] == 'baseline'}
    regressions = [r for r in rows if r['name'] != 'baseline' and not r['correct']
                   and r['id'] in baseline and baseline[r['id']]['correct']]
    (output / 'regressions.json').write_text(json.dumps(regressions, indent=2)+'\n', encoding='utf-8')
    return scores


def read_results(path, names, samples):
    expected = {s['id'] for s in samples}
    rows, seen = [], set()
    if not path.exists():
        return rows
    lines = path.read_text(encoding='utf-8').splitlines()
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines)-1:
                break  # Recover a power-loss-truncated final append.
            raise
        key = (row['id'], row['name'])
        if key in seen or row['id'] not in expected or row['name'] not in names:
            raise ValueError('Results contain duplicate or unexpected sample/configuration.')
        seen.add(key)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--media-root', type=Path, help='Override root when moving a manifest.')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--ratios', type=float, nargs='*', default=[0.25, 0.5, 0.75],
                    help='Visual fraction REMOVED; no values means baseline only.')
    ap.add_argument('--k', type=int, default=2)
    ap.add_argument('--frames', type=int, default=4)
    ap.add_argument('--tokens', type=int, default=8, help='Maximum MCQ output length; EOS enabled.')
    ap.add_argument('--warmup', type=int, default=2)
    ap.add_argument('--repeats', type=int, default=1)
    ap.add_argument('--max-image-side', type=int, default=768)
    ap.add_argument('--revision', default='main')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--domain-knowledge', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--validate-only', action='store_true', help='Check files without importing torch/loading weights.')
    args = ap.parse_args()
    if (args.frames < 1 or args.tokens < 1 or args.max_image_side < 1 or args.k < 1
            or args.warmup < 0 or args.repeats < 1 or any(not 0 <= r < 1 for r in args.ratios)
            or len(set(args.ratios)) != len(args.ratios)):
        ap.error('Invalid frame/token/k/size/warmup/repeat/ratio settings.')
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    if manifest.get('schema_version') != 1:
        ap.error('Unsupported manifest schema.')
    samples = manifest['samples']
    root = args.media_root or Path(manifest['media_root'])
    if args.media_root is None and not root.is_absolute():
        root = args.manifest.resolve().parent / root
    validate_samples(samples, root)
    if args.validate_only:
        print(f'Validated {len(samples)} questions, {len({s["group_id"] for s in samples})} complete groups; no GPU/model loaded.')
        return
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        ap.error('Results directory is nonempty; use a new directory or --resume.')
    if args.resume and not (args.output / 'run.json').exists():
        ap.error('--resume requires an existing run.json.')

    import torch
    import transformers
    from transformers import AutoConfig, AutoProcessor, LlavaOnevisionForConditionalGeneration
    from fastv_qwen2 import FastVQwen2
    if transformers.__version__ != '4.46.3' or not torch.cuda.is_available():
        raise RuntimeError('Requires transformers==4.46.3 and CUDA-enabled torch.')
    torch.manual_seed(args.seed)
    config = AutoConfig.from_pretrained(MODEL_ID, revision=args.revision)
    revision = getattr(config, '_commit_hash', None) or args.revision
    source_files = ('benchmark_driving.py', 'driving_data.py', 'fastv_qwen2.py')
    run = dict(model=MODEL_ID, revision=revision, manifest_sha256=sha256_file(args.manifest),
               media_sha256={str(p): sha256_file(p) for p in sorted({p for s in samples for p in media_paths(s, root)})},
               source_sha256={f: sha256_file(Path(__file__).parent/f) for f in source_files},
               torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__,
               gpu=torch.cuda.get_device_name(0), dtype='float16', attention='eager',
               settings={k: getattr(args, k) for k in ('k', 'frames', 'tokens', 'warmup', 'repeats', 'max_image_side', 'seed', 'ratios', 'domain_knowledge')},
               timing_scope='model_s: synchronized generate including vision; end_to_end_s: media loading/decoding + preprocessing + transfer + configure + generate + answer decoding. Excludes weights loading, hashes, warmup, zero check. TTFT observed in the same request by streamer.',
               memory_scope='Peak torch allocated memory, not whole-device/unified RAM.',
               protocol='Custom strict MCQ subset. Native OneVision video. Global FastV ranking; no per-frame quota.')
    args.output.mkdir(parents=True, exist_ok=True)
    run_path = args.output / 'run.json'
    if args.resume and json.loads(run_path.read_text(encoding='utf-8')) != run:
        raise RuntimeError('Resume settings/model/code/media differ; use a new results directory.')
    run_path.write_text(json.dumps(run, indent=2)+'\n', encoding='utf-8')
    names = ['baseline'] + [f'fastv_r{r:g}' for r in args.ratios]
    if len(set(names)) != len(names):
        raise ValueError('Ratios produce duplicate configuration names.')
    ratios = dict(zip(names, [None] + args.ratios))
    rows = read_results(args.output/'predictions.jsonl', names, samples) if args.resume else []
    done = {(r['id'], r['name']) for r in rows}
    with (args.output/'predictions.jsonl').open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row)+'\n')
    if len(done) == len(samples)*len(names):
        write_summary(args.output, rows, names, len(samples))
        print('Run already complete; summaries refreshed.')
        return
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=revision)
    model = LlavaOnevisionForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=revision, torch_dtype=torch.float16,
        low_cpu_mem_usage=True, attn_implementation='eager').eval().to('cuda:0')
    eos_id = model.generation_config.eos_token_id
    if eos_id is None:
        eos_id = processor.tokenizer.eos_token_id
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = eos_id[0] if isinstance(eos_id, list) else eos_id
    if pad_id is None:
        raise RuntimeError('Checkpoint supplies neither pad nor EOS token ID.')
    controller = FastVQwen2(model.language_model.model, k=args.k, ratio=0)
    warmed, checked = set(), set()

    def configure(inputs, visual_id, ratio):
        controller.enabled = ratio is not None
        controller.ratio = 0 if ratio is None else ratio
        controller.set_request(inputs['input_ids'], visual_id, allow_multiple_blocks=True)

    class FirstToken:
        def __init__(self):
            self.prompt_seen, self.first = False, None

        def put(self, value):
            if not self.prompt_seen:
                self.prompt_seen = True
            elif self.first is None:
                torch.cuda.synchronize()
                self.first = time.perf_counter()

        def end(self):
            pass

    def generate(inputs, visual_id, ratio):
        configure(inputs, visual_id, ratio)
        clock = FirstToken()
        torch.cuda.synchronize()
        start = time.perf_counter()
        sequence = model.generate(**inputs, max_new_tokens=args.tokens, do_sample=False,
                                  use_cache=True, num_beams=1, num_logits_to_keep=1,
                                  pad_token_id=pad_id, eos_token_id=eos_id, streamer=clock)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        if clock.first is None:
            raise RuntimeError('No generated token observed.')
        new = sequence[0, inputs['input_ids'].shape[1]:].tolist()
        answer = processor.tokenizer.decode(new, skip_special_tokens=True)
        return dict(answer=answer, generated_token_ids=new, generated_tokens=len(new),
                    model_s=elapsed, ttft_s=clock.first-start)

    try:
        with torch.inference_mode(), (args.output/'predictions.jsonl').open('a', encoding='utf-8', buffering=1) as predictions:
            for index, sample in enumerate(samples):
                order = names.copy()
                random.Random(args.seed+index).shuffle(order)
                for name in order:
                    if (sample['id'], name) in done:
                        continue
                    signature = ('video' if 'video' in sample else 'image', len(sample.get('images', [])))
                    if name not in warmed or signature not in checked:
                        inputs, visual_id, _ = prepare_inputs(sample, root, processor, model, args)
                        if signature not in checked:
                            base = generate(inputs, visual_id, None)
                            zero = generate(inputs, visual_id, 0.0)
                            if base['generated_token_ids'] != zero['generated_token_ids']:
                                raise RuntimeError('Zero-pruning output differs from baseline; aborting.')
                            checked.add(signature)
                            with (args.output/'checks.jsonl').open('a', encoding='utf-8') as checks:
                                checks.write(json.dumps(dict(id=sample['id'], signature=signature, zero_pruning_passed=True))+'\n')
                        if name not in warmed:
                            for _ in range(args.warmup):
                                generate(inputs, visual_id, ratios[name])
                            warmed.add(name)
                        del inputs
                    measurements = []
                    for repeat in range(args.repeats):
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        start = time.perf_counter()
                        inputs, visual_id, details = prepare_inputs(sample, root, processor, model, args)
                        torch.cuda.synchronize()
                        preprocess_s = time.perf_counter()-start
                        result = generate(inputs, visual_id, ratios[name])
                        result.update(end_to_end_s=time.perf_counter()-start, preprocess_s=preprocess_s,
                                      peak_torch_allocated_GiB=torch.cuda.max_memory_allocated()/2**30)
                        measurements.append(result)
                        if ratios[name] is not None:
                            actual_kept = int((inputs['input_ids'][0, controller.keep_indices] == visual_id).sum().item())
                            expected_kept = max(1, round(details['visual_tokens']*(1-ratios[name])))
                            if actual_kept != expected_kept:
                                raise RuntimeError('Pruning token-count invariant failed.')
                        del inputs
                    first = measurements[0]
                    prediction = parse_prediction(first['answer'], sample['choices'])
                    row = dict(id=sample['id'], name=name, group_id=sample['group_id'],
                               group_size=sample['group_size'], category=sample['category'],
                               question=sample['question'], choices=sample['choices'],
                               ground_truth=sample['answer'], prediction=prediction,
                               answer=first['answer'], correct=prediction == sample['answer'],
                               pruned_ratio=ratios[name], measurements=measurements, **details)
                    row['kept_visual_tokens'] = (details['visual_tokens'] if ratios[name] is None
                                                 else max(1, round(details['visual_tokens']*(1-ratios[name]))))
                    for key in ('model_s', 'ttft_s', 'end_to_end_s', 'preprocess_s'):
                        row[key] = statistics.median(m[key] for m in measurements)
                    row['peak_torch_allocated_GiB'] = max(m['peak_torch_allocated_GiB'] for m in measurements)
                    rows.append(row)
                    predictions.write(json.dumps(row)+'\n')
                    predictions.flush()
                    done.add((sample['id'], name))
                    write_summary(args.output, rows, names, len(samples))
                    print(f'[{index+1}/{len(samples)}] {name}: {prediction or "INVALID"}, correct={row["correct"]}, TTFT={row["ttft_s"]:.3f}s, total={row["end_to_end_s"]:.3f}s', flush=True)
    finally:
        controller.remove()
    scores = write_summary(args.output, rows, names, len(samples))
    for name, score in scores.items():
        print(f'{name}: accuracy={score["accuracy"]:.2%}, group_accuracy={score["group_accuracy"]:.2%}, model={score["model_s_mean"]:.3f}s, end_to_end={score["end_to_end_s_mean"]:.3f}s')
    print(f'Saved {args.output.resolve()}/summary.json and summary.csv')


if __name__ == '__main__':
    main()
