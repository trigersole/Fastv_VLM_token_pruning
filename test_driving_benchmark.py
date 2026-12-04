"""Dataset/scoring tests need no GPU or third-party dependencies."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from driving_data import (build_question, drivebench_samples, dvbench_samples,
                          ground_truth_letter, parse_prediction, select_groups,
                          summarize, validate_samples)
from benchmark_driving import make_summary, read_results, sample_frame_indices, write_summary


def drive_row():
    return dict(question='What is the motion of <c1,CAM_BACK,0.5,0.5>? Please select the correct answer from the following options: A. Going ahead. B. Turn left. C. Turn right.',
                answer='A', question_type='perception',
                image_path={'CAM_FRONT': 'data/nuscenes/samples/CAM_FRONT/front.jpg',
                            'CAM_BACK': 'data/nuscenes/samples/CAM_BACK/back.jpg'})


def dv_group(vid='10', field='Traffic_Flow'):
    return dict(video_id=vid, question_field=field, question_group=[
        dict(video_id=vid, question_field=field, question='What is the traffic flow?',
             options=['A. Two-way', 'B. One-way'], ground_truth='A. Two-way', domain_knowledge='Definitions.'),
        dict(video_id=vid, question_field=field, question='What is the traffic flow?',
             options=['A. One-way', 'B. Two-way'], ground_truth='B. Two-way')])


def result(sample, name='baseline', correct=True, duration=1.0):
    return dict(id=sample['id'], group_id=sample['group_id'], group_size=sample['group_size'],
                category=sample['category'], name=name,
                prediction=sample['answer'] if correct else None, correct=correct,
                model_s=duration, ttft_s=duration/2, preprocess_s=.1,
                end_to_end_s=duration+.1, peak_torch_allocated_GiB=1.0)


class DrivingChecks(unittest.TestCase):
    def test_drivebench_filters_mcq_and_selects_camera(self):
        rows, excluded = drivebench_samples([drive_row(), dict(question='Describe scene.', answer='Traffic.')])
        self.assertEqual(excluded, 1)
        self.assertEqual(rows[0]['choices'], {'A': 'Going ahead.', 'B': 'Turn left.', 'C': 'Turn right.'})
        self.assertEqual([i['camera'] for i in rows[0]['images']], ['CAM_BACK'])
        validate_samples(rows)

    def test_multiple_camera_order(self):
        raw = drive_row()
        raw['question'] = raw['question'].replace('<c1,CAM_BACK,0.5,0.5>', 'the ego vehicle')
        rows, _ = drivebench_samples([raw])
        self.assertEqual([i['camera'] for i in rows[0]['images']], ['CAM_FRONT', 'CAM_BACK'])

    def test_dvbench_groups_and_selection(self):
        rows, _ = dvbench_samples([dv_group(), dv_group('20', 'Weather')])
        chosen = select_groups(rows, 1, 42)
        self.assertEqual(len(chosen), 2)
        self.assertEqual([s['answer'] for s in chosen], ['A', 'B'])
        self.assertEqual(chosen, select_groups(rows, 1, 42))
        validate_samples(chosen)
        with self.assertRaises(ValueError):
            validate_samples(chosen[:1])

    def test_no_ground_truth_leakage(self):
        sample = dvbench_samples([dv_group()])[0][0]
        text = build_question(sample)
        self.assertNotIn(sample['id'], text)
        self.assertNotIn('Definitions:', text)
        self.assertEqual(text, build_question(dict(sample, answer='B')))
        self.assertIn('Definitions:', build_question(sample, True))

    def test_strict_outputs(self):
        for text in ['', 'A or B', 'The answer is A', 'A. Two-way', 'AB', 'Z']:
            self.assertIsNone(parse_prediction(text, ['A', 'B']))
        for text in ['A', 'a', ' A. ', '(A)']:
            self.assertEqual(parse_prediction(text, ['A', 'B']), 'A')
        with self.assertRaises(ValueError):
            ground_truth_letter('A. Wrong text', {'A': 'right', 'B': 'other'})

    def test_group_score(self):
        samples = dvbench_samples([dv_group()])[0]
        score = summarize([result(samples[0]), result(samples[1], correct=False)])
        self.assertEqual(score['accuracy'], .5)
        self.assertEqual(score['group_accuracy'], 0)
        self.assertEqual(score['invalid_answers'], 1)
        self.assertIsNone(summarize([result(samples[0])])['group_accuracy'])

    def test_frame_sampling(self):
        self.assertEqual(sample_frame_indices(10, 4), [0, 3, 6, 9])
        self.assertEqual(sample_frame_indices(2, 4), [0, 1])
        self.assertEqual(sample_frame_indices(10, 1), [5])
        with self.assertRaises(ValueError):
            sample_frame_indices(0, 4)

    def test_paired_summary_and_resume(self):
        sample = drivebench_samples([drive_row()])[0][0]
        rows = [result(sample, duration=2), result(sample, 'fastv_r0.5', False, 1)]
        score = make_summary(rows, ['baseline', 'fastv_r0.5'])['fastv_r0.5']
        self.assertEqual(score['model_speedup_vs_baseline'], 2)
        self.assertEqual(score['accuracy_change_pp'], -100)
        self.assertEqual(score['baseline_correct_now_wrong'], 1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/'predictions.jsonl'
            path.write_text(json.dumps(rows[0])+'\n{"incomplete":', encoding='utf-8')
            self.assertEqual(read_results(path, ['baseline', 'fastv_r0.5'], [sample]), rows[:1])
            write_summary(root, rows, ['baseline', 'fastv_r0.5'], 1)
            self.assertTrue(json.loads((root/'summary.json').read_text())['complete'])
            self.assertEqual(len(json.loads((root/'regressions.json').read_text())), 1)

    def test_cli_preparation_validation_and_missing_media(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'questions.jsonl'
            source.write_text(json.dumps(dv_group())+'\n', encoding='utf-8')
            (root/'10.mp4').write_bytes(b'file-existence placeholder; not decoded')
            manifest = root/'manifest.json'
            ready = subprocess.run([sys.executable, 'prepare_benchmark.py', '--dataset', 'dvbench',
                                    '--annotations', str(source), '--media-root', str(root),
                                    '--limit', '1', '--output', str(manifest)], capture_output=True, text=True)
            self.assertEqual(ready.returncode, 0, ready.stderr)
            check = subprocess.run([sys.executable, 'benchmark_driving.py', '--manifest', str(manifest),
                                    '--output', str(root/'results'), '--validate-only'], capture_output=True, text=True)
            self.assertEqual(check.returncode, 0, check.stderr)
            self.assertFalse((root/'results').exists())
            (root/'10.mp4').unlink()
            with self.assertRaises(FileNotFoundError):
                validate_samples(json.loads(manifest.read_text())['samples'], root)


if __name__ == '__main__':
    unittest.main(verbosity=2)
