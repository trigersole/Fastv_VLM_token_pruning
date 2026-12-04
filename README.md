# FastV on a roughly 1B VLM with an isolated uv environment

Target: Jetson Orin 64 GB, Python 3.12, CUDA 13.2, Linux aarch64.
Recommended checkpoint: llava-hf/llava-onevision-qwen2-0.5b-ov-hf.
Its language decoder is 0.5B; the full vision-language model is about 0.9B
parameters. The runner prints the actual parameter count after loading.

STATUS: This is an experimental Qwen2 adaptation of cached FastV, not the official
FastV implementation. The single-image path has run on the user's Orin, including
zero-pruning consistency and latency measurement. Driving/video accuracy still
needs on-device evaluation. Run the supplied numerical tests and smoke check
before benchmark claims. CPU correctness tests also run in GitHub Actions.

**Driving accuracy + speed:** see [BENCHMARKS.md](BENCHMARKS.md) for DriveBench
MCQs, native DVBench video QA, dataset preparation, paired accuracy/latency reports
and resumable runs. Start with a 50-group pilot.

## 1. uv and your other project

uv itself is a package manager. An activated environment belongs to a particular
project, not to uv globally. You can leave your other project and give this one
its own environment. Explicit interpreter paths below select this project's
environment even when your shell has another VIRTUAL_ENV active.

You do not need to uninstall uv or modify the other project.

Clone this repository on the Orin using its Linux terminal:

```bash
git clone https://github.com/trigersole/Fastv_VLM_token_pruning.git
cd ~/Fastv_VLM_token_pruning
uv venv --python /usr/bin/python3.12 ~/Fastv_VLM_token_pruning/.venv
```

For an existing checkout, use `git pull --ff-only` from this repository directory.
If this exact .venv already exists, reuse it; do not recreate it. No activation is
required for the explicit commands below. Activation is optional:

```bash
source ~/Fastv_VLM_token_pruning/.venv/bin/activate
```

If uv was installed inside the old environment and cannot be found after leaving
it, run `command -v uv` before deactivating to locate it. Normally uv's standalone
installer places it at ~/.local/bin/uv. A globally available uv executable can
manage arbitrarily many separate venvs.

## 2. Install CUDA PyTorch into this environment

PyTorch's official cu132 index includes Python 3.12 ARM64 wheels. NVIDIA documents
the CUDA 13.2 / JetPack 7+ route. Device execution must still be verified.

```bash
uv pip install --python ~/Fastv_VLM_token_pruning/.venv/bin/python \
  'torch==2.13.0+cu132' \
  --index https://download.pytorch.org/whl/cu132
```

The wheel's dependencies include Python-environment copies of CUDA libraries.
This does not replace /usr/local/cuda. We are using ordinary wheel dependencies,
not NVIDIA's optional system-library deduplication helper.

```bash
~/Fastv_VLM_token_pruning/.venv/bin/python - <<'PY'
import sys, torch
print('Python:', sys.executable)
print('Torch:', torch.__version__)
print('CUDA:', torch.version.cuda)
assert torch.cuda.is_available(), 'CUDA unavailable'
print('GPU:', torch.cuda.get_device_name(0))
x = torch.randn(1024, 1024, device='cuda', dtype=torch.float16)
y = x @ x
torch.cuda.synchronize()
print('FP16 GPU computation: PASSED')
PY
```

If CUDA fails, stop and keep the full traceback. Do not replace torch with an
unqualified PyPI install or silently use the CPU for a GPU benchmark.

## 3. Install the small-model dependencies

```bash
cd ~/Fastv_VLM_token_pruning
uv pip install --python ~/Fastv_VLM_token_pruning/.venv/bin/python -r requirements.txt
uv pip check --python ~/Fastv_VLM_token_pruning/.venv/bin/python
```

This port pins stock Transformers 4.46.3 and its compatible tokenizer. It does
NOT use the old modified Transformers fork supplied by the original FastV repo.
Do not install that old fork into this environment; it does not support this
OneVision/Qwen2 route. Do not upgrade Transformers without updating the port.

Torch 2.13 is selected for the current CUDA wheel availability. The combination
with this older Transformers release still needs on-device validation. Report
any dependency/import error rather than changing the pinned versions ad hoc.
Torchvision is not required for these PIL-based OneVision scripts.

## 4. Run small correctness tests first

These use a tiny random Qwen2 on CPU and download no model checkpoints:

```bash
cd ~/Fastv_VLM_token_pruning
~/Fastv_VLM_token_pruning/.venv/bin/python test_fastv_qwen2.py
```

Checks cover:

- Zero pruning versus the original Qwen2 prefill and decode logits.
- Visual-token removal with text tokens preserved.
- Different cache lengths before/after the pruning layer.
- New requests clearing the previous pruning state.
- Cached decode logits versus full recomputation with the same frozen visual
  selection and original RoPE positions.
- Explicit opt-in for multiple camera-image blocks, with cached-logit checks.
- Native OneVision video generation and zero-pruning checks on a tiny model.

If any check fails, stop and provide its traceback. Passing these tests validates
these decoder invariants, not pretrained-model accuracy or real-world quality.

## 5. Run the small VLM baseline

Place one image at ~/Fastv_VLM_token_pruning/test.jpg, then:

```bash
cd ~/Fastv_VLM_token_pruning
~/Fastv_VLM_token_pruning/.venv/bin/python run_small.py \
  --image test.jpg --mode baseline --tokens 32 --output baseline.json
```

The first run downloads the model. It resolves the checkpoint revision and uses
that revision for processor and weights, then records it in the output JSON.
For later reproducibility pass --revision followed by the recorded hash.

Images are converted to RGB and limited to a longest side of 768 pixels by
default before processing. Change --max-image-side if needed, but use exactly
the same setting for baseline and pruning. OneVision's image splitting means
the visual-token count is variable; the script reads the processor-expanded
image-token positions instead of assuming the old LLaVA count of 576.

## 6. Enable experimental FastV

```bash
~/Fastv_VLM_token_pruning/.venv/bin/python run_small.py \
  --image test.jpg --mode smoke --k 2 --ratios 0.5 \
  --tokens 32 --output smoke.json
```

This checks that zero pruning gives identical greedy output tokens on the real
model, then compares baseline and 50% visual pruning. It records first prefill
and decode query lengths and cache lengths at early/pruning/final layers.

Algorithm:

1. Run the first k decoder layers on the full image/text token sequence.
2. In layer k-1, average attention heads for the last prompt-token query.
3. Rank only image-token positions using these attention scores.
4. Keep the highest-scoring fraction, preserving their sequence order and all
   text tokens. Physically shorten the hidden-state tensor from layer k onward.
5. Preserve original RoPE positions, including the gaps left by dropped tokens.
6. Keep full KV caches for early layers and shorter caches for deeper layers.
   Subsequent generated tokens attend to that same selected visual context.

This is the cached/static-selection variant. It does not reselect image tokens
for every generated output token. It does not need retraining. Accuracy on
OneVision after pruning has not been established here and must be measured.

## 7. Benchmark after all correctness checks pass

```bash
~/Fastv_VLM_token_pruning/.venv/bin/python run_small.py \
  --image test.jpg --mode benchmark --k 2 --ratios 0.25 0.5 0.75 \
  --tokens 32 --warmup 2 --repeats 5 --output benchmark.json
```

For device telemetry, run in a second terminal:

```bash
tegrastats --interval 1000 --logfile ~/Fastv_VLM_token_pruning/tegrastats.log
```

Keep power mode, clock policy, cooling, prompt and image settings fixed. Close
other GPU workloads for this first experiment. Repeat with ratios in reverse
order to check thermal/order effects. Evaluate multiple images/questions and
the appropriate dataset metric before selecting a pruning ratio.

The JSON includes:

- One-token generate latency (vision + projection + language-model prefill).
- Total fixed-length generate latency, overall output tokens/s and raw timings.
- An approximate decode ms/token from separate N-token and one-token requests:
  (median total - median first-token) / (N-1). This is not direct decode profiling.
- Peak PyTorch-allocated memory, which is not whole-device RAM.
- Output answers, actual image token count, selected fraction and cache traces.

Downloads, model loading, CPU image preprocessing and input transfer occur outside
the timing. Vision encoding is inside generation. CUDA is synchronized around
each timed generate call. Warmups are excluded. Both variants use eager attention
and KV caching. Forced output length is for consistent timing, not a quality metric.

This isolates pruning within eager attention. A deployment-speed claim also needs
a compatible optimized unpruned baseline (e.g. SDPA), separate phase profiling,
representative task evaluation and power/memory measurements. These additional
experiments are not included in this first validation package.

On a small model, vision encoding and Python/pruning overhead can dominate, so
50% fewer visual tokens does not guarantee a latency gain. Token pruning does
not reduce stored model weights or vision-encoder computation.

## 8. Scope and failure handling

Supported: batch size 1, no padding, FP16 CUDA inference, DynamicCache, eager
attention and one-token-at-a-time decode. run_small.py takes one image;
benchmark_driving.py adds named camera images and one native OneVision video.
Multiple image blocks require explicit controller opt-in. Visual ranking is
global; there are no per-camera or per-frame quotas.

Unsupported: training, beams, simultaneous requests sharing one patched model,
padded batches, static/sliding-window caches, flash
attention, full output_attentions/output_hidden_states, and torch.compile.
Create one controller/model per independent worker, or serialize requests.

Do not apply the previous 7B runner or its hardcoded processor assumptions to
this checkpoint. This package is separate and intended to be validated first.

To uninstall a package from this environment only:

```bash
uv pip uninstall --python ~/Fastv_VLM_token_pruning/.venv/bin/python PACKAGE_NAME
```

After validation, record the exact installed environment:

```bash
uv pip freeze --python ~/Fastv_VLM_token_pruning/.venv/bin/python > requirements-installed.txt
```

Retain test output, smoke.json, benchmark.json, the environment snapshot and
tegrastats.log. The project is a Python script workflow using uv pip; no uv sync
or shared pyproject configuration is needed for this first deployment.

## Sources

- FastV official repository: https://github.com/pkunlp-icler/FastV
- OneVision checkpoint: https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf
- Original model parameter count: https://huggingface.co/lmms-lab/llava-onevision-qwen2-0.5b-ov
- Qwen2 implementation: https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/qwen2/modeling_qwen2.py
- OneVision implementation: https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/llava_onevision/modeling_llava_onevision.py
- Explicit uv environment selection: https://docs.astral.sh/uv/pip/environments/
- NVIDIA current JetPack/CUDA PyTorch guidance: https://docs.nvidia.com/holoscan/sdk-user-guide/5-0-latest/setup/additional-setup/pytorch
- CUDA 13.2 official wheels: https://download.pytorch.org/whl/cu132/torch/
