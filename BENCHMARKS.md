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
a single option letter or one leading labelled option, such as A. Going ahead.
The explicit letter determines accuracy; descriptive text cannot override it.
Ambiguous/multiple labelled options, empty output and arbitrary prose remain invalid.
The original letter-only compliance rate is retained during offline rescoring. No LLM judge/API is used.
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

## Answers such as "A. Going ahead." were marked INVALID

Those outputs have an explicit option label. The scoring parser now accepts it.
The letter remains authoritative: B. Going ahead. is wrong when the reference is A.
It is never silently converted to A based on descriptive text.

Correct saved results without loading the model or changing original timings:

~~~bash
.venv/bin/python rescore_driving.py \
  --results results/drivebench_rain_50 \
  --manifest drivebench_rain_50/manifest.json
~~~

This writes a new results/drivebench_rain_50_rescored directory with corrected
summary.csv, summary.json and predictions.jsonl. Original results remain intact.
The receipt includes original file hashes, previous scores and strict letter-only
format compliance. Incomplete runs remain marked incomplete. A truncated final
JSONL append is reported and excluded; earlier malformed lines fail.

If the original benchmark was paused, it can still be completed with its original
command plus --resume, provided its three inference source files and settings have
not changed. Installing only mcq_scoring.py and rescore_driving.py does not alter
those files or the original run's code hashes. Rescore again into a new output
directory once the run completes. Switching to updated inference code requires
a new output directory rather than mixing code versions under --resume.

To install only offline rescoring while retaining an interrupted run's exact
inference sources:

~~~bash
git fetch origin
git restore --source=origin/fix-mcq-answer-parsing --worktree -- mcq_scoring.py rescore_driving.py
~~~

These two new files are sufficient for the command above. The original runner
can finish its existing run under the old parser and --resume; rescore afterward.
To use the corrected parser for future inference, check out the fix branch and
start a new results directory. Do not reuse an old run after changing its source.
