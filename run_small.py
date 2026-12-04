"""LLaVA-OneVision ~0.9B baseline and experimental cached FastV benchmark."""
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--image', type=Path, required=True)
    ap.add_argument('--question', default='Describe the image in detail.')
    ap.add_argument('--mode', choices=['baseline', 'smoke', 'benchmark'], default='smoke')
    ap.add_argument('--k', type=int, default=2)
    ap.add_argument('--ratios', type=float, nargs='+', default=[0.5])
    ap.add_argument('--tokens', type=int, default=32)
    ap.add_argument('--warmup', type=int, default=2)
    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--max-image-side', type=int, default=768)
    ap.add_argument('--revision', default='main')
    ap.add_argument('--output', type=Path, default=Path('small_results.json'))
    args = ap.parse_args()
    if not args.image.is_file() or args.tokens < 2 or args.repeats < 1 or args.warmup < 0:
        ap.error('Require an existing image, tokens >= 2, repeats >= 1 and warmup >= 0.')
    if args.max_image_side < 1 or any(not 0 <= r < 1 for r in args.ratios):
        ap.error('Require max-image-side >= 1 and 0 <= ratios < 1.')

    import torch
    import transformers
    from PIL import Image
    from transformers import AutoConfig, AutoProcessor, LlavaOnevisionForConditionalGeneration
    from fastv_qwen2 import FastVQwen2

    if transformers.__version__ != '4.46.3':
        raise RuntimeError('Install this package requirements, including transformers==4.46.3.')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; validate CUDA-enabled torch in this environment first.')
    model_id = 'llava-hf/llava-onevision-qwen2-0.5b-ov-hf'
    config = AutoConfig.from_pretrained(model_id, revision=args.revision)
    revision = getattr(config, '_commit_hash', None) or args.revision
    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    model = LlavaOnevisionForConditionalGeneration.from_pretrained(
        model_id, revision=revision, torch_dtype=torch.float16,
        low_cpu_mem_usage=True, attn_implementation='eager',
    ).eval().to('cuda:0')
    count = sum(p.numel() for p in model.parameters())
    print(f'Model parameters: {count:,}; revision: {revision}', flush=True)
    messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': args.question}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    with Image.open(args.image) as raw:
        image = raw.convert('RGB')
        original_size = image.size
        image.thumbnail((args.max_image_side, args.max_image_side), Image.Resampling.LANCZOS)
    # Images and prompt are identical for every pruning ratio.
    inputs = processor(text=prompt, images=image, return_tensors='pt').to('cuda:0', torch.float16)
    ids = inputs['input_ids']
    visual_count = int((ids == model.config.image_token_index).sum().item())
    if visual_count < 2 or ids.shape[0] != 1 or not bool(inputs['attention_mask'].all()):
        raise RuntimeError('Expected a single unpadded prompt with expanded image tokens.')
    print(f'Input tokens: {ids.shape[1]}; image tokens: {visual_count}', flush=True)
    control = None

    def generate(n):
        return model.generate(
            **inputs, min_new_tokens=n, max_new_tokens=n, do_sample=False,
            use_cache=True, num_logits_to_keep=1,
        )

    def configure(ratio):
        if control is not None:
            control.enabled = ratio is not None
            if ratio is not None:
                control.ratio = ratio
            control.set_request(ids, model.config.image_token_index)

    report = {
        'model': model_id, 'revision': revision, 'parameters': count,
        'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
        'transformers': transformers.__version__, 'gpu': torch.cuda.get_device_name(0),
        'dtype': 'float16', 'attention': 'eager', 'use_cache': True,
        'image_sha256': hashlib.sha256(args.image.read_bytes()).hexdigest(),
        'original_image_size': original_size, 'processed_image_size': image.size,
        'input_tokens': ids.shape[1], 'image_tokens': visual_count,
        'question': args.question, 'k': args.k, 'tokens': args.tokens,
        'timing_scope': 'Synchronized generate with GPU-ready inputs; excludes download, loading and CPU preprocessing; includes vision encoder.',
        'results': [],
    }
    with torch.inference_mode():
        baseline = generate(args.tokens)
        torch.cuda.synchronize()
        if args.mode != 'baseline':
            control = FastVQwen2(model.language_model.model, k=args.k, ratio=0)
            configure(0)
            zero = generate(args.tokens)
            torch.cuda.synchronize()
            if not torch.equal(baseline, zero):
                raise RuntimeError('Zero-pruning greedy output differs from baseline. Investigate before benchmarking.')
            report['r0_tokens_equal_baseline'] = True
            print('Zero-pruning consistency: PASSED', flush=True)
        for ratio in [None] + (args.ratios if control is not None else []):
            configure(ratio)
            seq = generate(args.tokens)
            torch.cuda.synchronize()
            name = 'baseline' if ratio is None else f'fastv_r{ratio:g}'
            answer = processor.tokenizer.decode(seq[0, ids.shape[1]:], skip_special_tokens=True)
            row = {'name': name, 'pruned_ratio': ratio, 'answer': answer}
            if ratio is not None:
                row['trace'] = control.trace
                kept = max(1, round(visual_count * (1-ratio)))
                dropped = visual_count - kept
                row['kept_image_tokens'] = kept
                for step_index, step in enumerate(control.trace):
                    for layer in step:
                        expected_cache = ids.shape[1] + step_index - (dropped if layer['layer'] >= args.k else 0)
                        expected_query = (ids.shape[1] - (dropped if layer['layer'] >= args.k else 0)) if step_index == 0 else 1
                        if layer['cache_tokens'] != expected_cache or layer['query_tokens'] != expected_query:
                            raise RuntimeError(f'Invalid pruning/cache trace: {layer}')
            print(f'{name}: {answer}', flush=True)
            if args.mode == 'benchmark':
                for _ in range(args.warmup):
                    generate(1)
                    generate(args.tokens)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                samples = []
                for _ in range(args.repeats):
                    sample = {}
                    for n, key in [(1, 'first_token_s'), (args.tokens, 'total_s')]:
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        result = generate(n)
                        torch.cuda.synchronize()
                        sample[key] = time.perf_counter() - start
                        if result.shape[1] - ids.shape[1] != n:
                            raise RuntimeError('Unexpected generated output length.')
                        del result
                    samples.append(sample)
                first = statistics.median(s['first_token_s'] for s in samples)
                total = statistics.median(s['total_s'] for s in samples)
                row.update({
                    'samples': samples, 'first_token_s_median': first,
                    'total_s_median': total, 'overall_tokens_per_s': args.tokens / total,
                    'decode_ms_per_token_estimate': 1000*(total-first)/(args.tokens-1),
                    'peak_torch_allocated_GiB': torch.cuda.max_memory_allocated()/2**30,
                })
                print(f'TTFT {first:.4f}s; total {total:.4f}s', flush=True)
            report['results'].append(row)
    if control is not None:
        control.remove()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(f'Saved {args.output.resolve()}', flush=True)


if __name__ == '__main__':
    main()
