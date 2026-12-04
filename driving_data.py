"""Dataset conversion and strict MCQ scoring; standard library only."""
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

CAMERAS = ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
           'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT')


def read_annotations(path):
    text = Path(path).read_text(encoding='utf-8-sig')
    if Path(path).suffix.lower() == '.jsonl':
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        rows = json.loads(text)
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError('Expected a JSON list or JSONL objects, not raw metadata.')
    return rows


def parse_prediction(text, letters):
    """Accept a single letter with optional punctuation; never fish inside prose."""
    match = re.fullmatch(r'\s*\(?([A-Z])\)?[.。]?\s*', text.upper())
    return match[1] if match and match[1] in letters else None


def split_options(text):
    matches = list(re.finditer(r'(?<!\w)([A-Z])[.)]\s+', text))
    choices = {}
    for i, match in enumerate(matches):
        if match[1] in choices:
            raise ValueError('Duplicate option labels; inspect annotation.')
        choices[match[1]] = text[match.end():matches[i+1].start() if i+1 < len(matches) else len(text)].strip()
    if not 2 <= len(choices) <= 26 or list(choices) != list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'[:len(choices)]):
        raise ValueError('Expected sequential A., B., ... option labels.')
    return choices


def normalize_choices(options):
    if isinstance(options, dict):
        choices = {str(k).strip().rstrip('.)'): str(v).strip() for k, v in options.items()}
    elif isinstance(options, list):
        if all(re.match(r'^[A-Z][.)]\s+', str(v)) for v in options):
            choices = split_options(' '.join(options))
        else:
            choices = {chr(65+i): str(v) for i, v in enumerate(options)}
    else:
        choices = split_options(str(options))
    if not 2 <= len(choices) <= 26 or any(not v for v in choices.values()):
        raise ValueError('Require at least two nonempty choices.')
    return choices


def ground_truth_letter(value, choices):
    value = str(value).strip()
    if value in choices:
        return value
    labelled = re.match(r'^([A-Z])[.)]\s+', value)
    if labelled and labelled[1] in choices:
        if value[labelled.end():].strip() != choices[labelled[1]].strip():
            raise ValueError('Ground-truth option text disagrees with its label.')
        return labelled[1]
    exact = [k for k, v in choices.items() if v.strip() == value]
    if len(exact) == 1:
        return exact[0]
    raise ValueError(f'Cannot map ground truth {value!r} to a unique option.')


def drivebench_samples(rows):
    """Clean/corrupted official flat schema. Exclude non-MCQ rows explicitly."""
    result, excluded = [], 0
    marker = 'Please select the correct answer from the following options:'
    for index, row in enumerate(rows):
        question = row.get('question', '')
        if 'options' in row:
            choices = normalize_choices(row['options'])
        elif marker in question:
            question, option_text = question.split(marker, 1)
            choices = split_options(option_text)
        else:
            excluded += 1
            continue
        answer = ground_truth_letter(row['answer'], choices)
        paths = row.get('image_path')
        if not isinstance(paths, dict) or not paths:
            raise ValueError(f'DriveBench row {index}: expected camera-to-path image_path.')
        referenced = set(re.findall(r'<[^,<>]+,(CAM_[A-Z_]+),[^<>]+>', question))
        if referenced - set(paths):
            raise ValueError(f'Question references missing cameras: {referenced - set(paths)}')
        names = [c for c in CAMERAS if c in paths and (not referenced or c in referenced)]
        if not names:
            raise ValueError(f'DriveBench row {index}: no recognized cameras.')
        uid = f'drivebench:{index}'
        result.append(dict(id=uid, group_id=uid, group_size=1,
                           category=row.get('question_type', 'unknown'),
                           question=question.strip(), choices=choices, answer=answer,
                           images=[dict(camera=c, path=paths[c]) for c in names],
                           source_index=index, frame_token=row.get('frame_token')))
    return result, excluded


def dvbench_samples(rows):
    """Keep complete official option-permutation groups for GroupEval."""
    result, seen = [], set()
    for index, row in enumerate(rows):
        group = row.get('question_group')
        if not isinstance(group, list) or not group:
            raise ValueError('DVBench requires grouped question_bank JSONL, not raw metadata.')
        vid, field = str(row['video_id']), str(row['question_field'])
        gid = f'dvbench:{vid}:{field}'
        if gid in seen:
            raise ValueError(f'Duplicate DVBench group: {gid}')
        seen.add(gid)
        for permutation, item in enumerate(group):
            if str(item['video_id']) != vid or item['question_field'] != field:
                raise ValueError(f'Inconsistent video/field within {gid}')
            choices = normalize_choices(item['options'])
            result.append(dict(id=f'{gid}:{permutation}', group_id=gid,
                               group_size=len(group), category=field,
                               question=item['question'], choices=choices,
                               answer=ground_truth_letter(item['ground_truth'], choices),
                               video=f'{vid}.mp4', video_id=vid,
                               domain_knowledge=item.get('domain_knowledge', ''),
                               source_index=index))
    return result, 0


def select_groups(samples, limit, seed):
    """Round-robin categories; limit counts groups, never splits permutations."""
    if limit < 0:
        raise ValueError('limit must be nonnegative (0 means all groups).')
    groups, categories = {}, defaultdict(list)
    for sample in samples:
        groups.setdefault(sample['group_id'], []).append(sample)
    for gid, members in groups.items():
        categories[members[0]['category']].append(gid)
    rng = random.Random(seed)
    for gids in categories.values():
        rng.shuffle(gids)
    selected = []
    while any(categories.values()) and (not limit or len(selected) < limit):
        for category in sorted(categories):
            if categories[category] and (not limit or len(selected) < limit):
                selected.append(categories[category].pop())
    return [s for gid in selected for s in groups[gid]]


def media_paths(sample, root):
    paths = [sample['video']] if 'video' in sample else [i['path'] for i in sample['images']]
    return [Path(p) if Path(p).is_absolute() else Path(root) / p for p in paths]


def validate_samples(samples, media_root=None):
    seen, groups = set(), defaultdict(list)
    for sample in samples:
        if sample['id'] in seen:
            raise ValueError(f'Duplicate sample id: {sample["id"]}')
        seen.add(sample['id'])
        if sample['answer'] not in sample['choices'] or not sample['question'].strip():
            raise ValueError(f'Invalid answer/question in {sample["id"]}')
        if ('video' in sample) == ('images' in sample):
            raise ValueError('Each sample requires exactly one of video or images.')
        if 'images' in sample and not sample['images']:
            raise ValueError('Empty images list.')
        groups[sample['group_id']].append(sample)
        if media_root is not None:
            for path in media_paths(sample, media_root):
                if not path.is_file():
                    raise FileNotFoundError(f'Missing media for {sample["id"]}: {path}')
    if not samples:
        raise ValueError('No eligible multiple-choice questions.')
    for gid, members in groups.items():
        if any(s['group_size'] != len(members) for s in members):
            raise ValueError(f'Incomplete permutation group: {gid}')


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def build_question(sample, domain_knowledge=False):
    # Ground-truth labels, group IDs, and video filenames are never prompted.
    parts = []
    if domain_knowledge and sample.get('domain_knowledge'):
        parts.append('Definitions: ' + sample['domain_knowledge'])
    parts.append(sample['question'])
    parts.extend(f'{key}. {value}' for key, value in sample['choices'].items())
    parts.append('Respond with exactly one option letter and nothing else.')
    return '\n'.join(parts)


def summarize(rows):
    if not rows:
        raise ValueError('Cannot summarize empty results.')
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['group_id']].append(row)
    complete = [items for items in grouped.values()
                if len(items) == items[0]['group_size']]
    by_category = {}
    for category in sorted({r['category'] for r in rows}):
        items = [r for r in rows if r['category'] == category]
        by_category[category] = dict(n=len(items), accuracy=sum(r['correct'] for r in items)/len(items))
    return dict(n=len(rows), accuracy=sum(r['correct'] for r in rows)/len(rows),
                invalid_answers=sum(r['prediction'] is None for r in rows),
                complete_groups=len(complete), total_groups=len(grouped),
                group_accuracy=(sum(all(r['correct'] for r in items) for items in complete)/len(complete)
                                if complete else None), by_category=by_category)
