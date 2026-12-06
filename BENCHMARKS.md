# Driving accuracy and speed benchmarks on Orin

This adds paired evaluation with the existing OneVision/Qwen2 model:

| Dataset | Input | Evaluation |
| --- | --- | --- |
| DriveBench | One or more named camera images | Multiple-choice subset and per-category accuracy |
| DVBench | Ordered frames through the native video processor | Question accuracy, per-category accuracy, all-permutations-correct group accuracy |

No training is required. Ratios mean the fraction of visual tokens **removed**.
With --k 2, ranking uses attention after two full decoder layers and shortens
the sequence at layer index 2. Baseline and pruning both use eager attention
and KV caching.

## Update and install

Run on the Orin in the existing project:

~~~bash
cd ~/Fastv_VLM_token_pruning
git pull --ff-only
uv pip install --python .venv/bin/python -r requirements-benchmark.txt
.venv/bin/python -m unittest -v test_driving_benchmark test_fastv_qwen2 test_video_io
~~~

This preserves the working CUDA torch and pinned Transformers installation.
PyAV is the extra dependency for CPU video decoding. DriveBench only needs the
existing requirements.txt. If PyAV has no wheel for your platform, start with
DriveBench; do not replace torch to install a decoder.
Tests use random tiny CPU models and a synthetic MP4, with no weight downloads.


## Already downloaded the full dataset on your laptop?

Keep it there. Build a small ZIP and transfer only that ZIP to Orin.

In the repository folder on your **laptop**, run Python (no torch or pip install):

~~~powershell
git pull --ff-only
py pack_benchmark.py --source "D:\path\to\downloaded_dataset.zip"
~~~

Replace the source with your actual folder, ZIP, TAR or TAR.GZ path. The default
is a fixed 50-group DriveBench pilot. It downloads only the small clean question
annotations automatically and reads only selected media into the new ZIP.
JPEG/video bytes are not recompressed. Shared images are copied once.
The full original dataset is never deleted or moved.
For already downloaded annotations, append --annotations "D:\path\drivebench-test.json".
Compressed TARs need sequential scans and can be slower than ZIPs/directories.

The result is **drivebench_pilot.zip**. Its actual size and unique image count
are printed. Copy it to ~/Fastv_VLM_token_pruning on Orin, then run:

~~~bash
cd ~/Fastv_VLM_token_pruning
git pull --ff-only
unzip drivebench_pilot.zip
.venv/bin/python benchmark_driving.py \
  --manifest drivebench_pilot/manifest.json \
  --output results/drivebench_pilot \
  --k 2 --ratios 0.25 0.5 0.75
~~~

No new model or ML dependencies are needed on the laptop. DriveBench on Orin
uses the environment you already validated. Results go to
results/drivebench_pilot/summary.csv and summary.json. Append --resume if interrupted.

For a larger subset use --limit 300 --output drivebench_300.zip. Keep the same
bundle for every pruning ratio. Missing/ambiguous media causes an error rather
than changing which questions are evaluated.
For DVBench, also pass --dataset dvbench and --annotations <question-bank.jsonl>;
the source should contain the matching cropped clips.

## 1. DriveBench: image accuracy first

Get the image archive from the official
[data preparation page](https://github.com/worldbench/DriveBench/blob/main/docs/DATA_PREPAER.md).
Its Google Drive image link provides the images; the Hugging Face annotations
only contain paths. Extract so this layout exists:

~~~text
~/Fastv_VLM_token_pruning/data/nuscenes/samples/CAM_FRONT/....jpg
~/Fastv_VLM_token_pruning/data/nuscenes/samples/CAM_BACK/....jpg
~~~

Prepare a fixed 50-group pilot. This downloads clean annotations, selects MCQs
with seed 42, and checks every required image exists:

~~~bash
.venv/bin/python prepare_benchmark.py \
  --dataset drivebench --download-drivebench \
  --media-root . --limit 50 --seed 42 \
  --output data/drivebench_50.json

.venv/bin/python benchmark_driving.py \
  --manifest data/drivebench_50.json --output results/drivebench_50 \
  --validate-only

.venv/bin/python benchmark_driving.py \
  --manifest data/drivebench_50.json --output results/drivebench_50 \
  --k 2 --ratios 0.25 0.5 0.75 --tokens 8 --warmup 2 --repeats 1
~~~

For downloaded annotations replace --download-drivebench with
--annotations data/drivebench-test.json. For corruption experiments use the
official corruption annotations and matching image paths in a separate manifest.

Only questions with explicit A/B/... options are scored. Open-ended and yes/no
rows without such options are excluded and counted. Camera references such as
<c1,CAM_BACK,0.5,0.5> select referenced cameras, matching official preprocessing.
Without camera references, all supplied cameras appear in the official order.
Images are separate named camera views, not a collage; normalized coordinates
remain relative to their original image.

Use an empty ratio list for a baseline-only pilot: --ratios with no values.
For a larger experiment prepare a new manifest with --limit 300 or --limit 0
(all eligible groups), then use a new results directory. Selection round-robins
categories with deterministic shuffling within categories. It prioritizes coverage,
not an unbiased estimate of the original category distribution.

## 2. DVBench: driving video experiment

Obtain grouped question-bank JSONL and the corresponding cropped videos from
the [official DVBench repository/authors](https://github.com/tong-zeng/DVBench).
The inspected public snapshot only contains a small example question bank and
sample clip, not the full 10,000-question data. Its example clip ID does not
match its example question-bank IDs. Acquire matching videos and annotations
before running this evaluation. Raw dvbench_raw_metadata.json is not a question
bank and is never used as model input; it includes ground-truth event information.

Organize the acquired data as:

~~~text
data/dvbench/question_bank.jsonl
data/dvbench/Cropped_Videos/151866556.mp4
data/dvbench/Cropped_Videos/151859869.mp4
...one <video_id>.mp4 for each required clip...
~~~

~~~bash
.venv/bin/python prepare_benchmark.py \
  --dataset dvbench \
  --annotations data/dvbench/question_bank.jsonl \
  --media-root data/dvbench/Cropped_Videos \
  --limit 50 --seed 42 --output data/dvbench_50.json

.venv/bin/python benchmark_driving.py \
  --manifest data/dvbench_50.json --output results/dvbench_f4 \
  --frames 4 --k 2 --ratios 0.25 0.5 0.75 \
  --tokens 8 --warmup 2 --repeats 1
~~~

The limit counts **groups**, preserving every option permutation. Thus 50 groups
may mean more than 50 generated answers. Group accuracy requires every
permutation in a group to be correct. Missing files stop preparation instead
of silently shrinking the accuracy denominator.

Frame sampling is uniform by decoded frame index, including the first/last
when the budget is at least two. Short clips have no duplicated frames.
After the 4-frame pilot, try --frames 8 --output results/dvbench_f8 with the
same manifest. Prompt + output context length is checked before generation.
Actual frame indices and processor-expanded token counts are recorded.

Video uses the processor's video placeholder and native pooled video features,
answering each clip question jointly from ordered frames. FastV uses the
video-token ID and ranks all expanded visual tokens globally; it does not
enforce a per-frame minimum. Multi-camera image ranking is global as well.
This is an experimental extension of the port, not a new pruning algorithm.

DVBench definitions are excluded by default. Add --domain-knowledge for a
separate experiment that includes supplied definitions, never ground-truth
answers or event narratives. Use a different results directory.

## Outputs

| File | Contents |
| --- | --- |
| summary.json | Completion state, accuracy, group/category accuracy, latency and paired speedup |
| summary.csv | One configuration per row for spreadsheets |
| predictions.jsonl | Questions, references, generated answers/tokens, frame indices, pruning counts and repeated timings |
| regressions.json | Baseline-correct questions made wrong/invalid by pruning |
| run.json | Model revision, manifest/media/code hashes, environment and settings |
| checks.jsonl | Zero-pruning checks performed after startup |

Accuracy is against **ground truth**, not baseline agreement. Output must be
a single option letter (optional parentheses/period). Empty, ambiguous and
explanatory responses are invalid and count as wrong. No LLM judge/API is used.
Natural EOS stopping remains enabled; --tokens 8 is a maximum. Only the first
repeat is scored; all repeated outputs and token counts are saved.

Timing scopes:

- model_s: synchronized generate from GPU-ready inputs, including vision encoding,
  projection, language prefill and generated tokens.
- ttft_s: first generated token observed by a streamer in that same request,
  not a second one-token request or isolated prefill measurement.
- end_to_end_s: CPU media loading/decoding, processing, transfer, configuration,
  generation and text decoding. Excludes downloads, weights loading, hashes,
  warmups and zero checks.
- Video decoding uses two sequential passes to establish frame count and collect
  frames. End-to-end includes this conservative offline reader; it does not
  measure an optimized live-camera pipeline.

Per-question repeat medians are aggregated as mean and p95 across questions.
Paired speedup is the ratio of summed baseline/pruned times on identical
questions. Variable EOS lengths are visible in raw data; a shorter MCQ response
does not establish faster decoding throughput. Keep the existing
run_small.py --mode benchmark --tokens 32 test for fixed-length image throughput.

Configuration order is reproducibly shuffled per question. Each configuration
warms up on its first request after startup. After the pilot use --repeats 3
for more stable timings. Keep frame count, resolution, model revision, power
mode, clock policy, cooling and other workloads fixed. Log telemetry separately:

~~~bash
tegrastats --interval 1000 --logfile tegrastats-driving.log
~~~

Peak PyTorch allocation is not whole-device Jetson unified RAM. Inputs are
identical across pruning settings. An optimized unpruned attention baseline
would be a separate deployment experiment; all settings here use eager attention.

## Interrupted runs

Repeat the exact command with --resume. Completed question/configuration pairs
are skipped; a truncated final JSONL append is recovered. Model, media, code and
settings must match. Partial summary files have complete: false; incomplete
permutation groups do not receive a group score. Pin --revision to the hash in
run.json for reproducibility across future checkpoint updates.
Changed settings/code require a new output directory.

## Scope

These are **custom MCQ subset evaluations** with a strict answer-only prompt,
not full DriveBench mixed-task scores or exact DVBench leaderboard reproductions.
Published comparisons require the full data, prescribed frame/prompt protocol
and official evaluator. This runner measures paired accuracy versus cost on Orin.
Driving QA does not directly measure vehicle-control performance.

Check unpruned accuracy and invalid-response rate before interpreting pruning
losses. If the baseline cannot solve a category, preserving its score says little
about pruning quality there. Inspect regressions and expand the held-out subset
after the pilot, especially for small objects and temporal reasoning.
