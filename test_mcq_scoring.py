"""Regression cases from Orin: label + text outputs must retain wrong letters."""
import json
import tempfile
import unittest
from pathlib import Path

from mcq_scoring import parse_prediction, parse_strict_prediction
from rescore_driving import rescore


class ScoringChecks(unittest.TestCase):
    def test_option_text_is_accepted_but_wrong_letter_stays_wrong(self):
        choices = {'A': 'Going ahead.', 'B': 'Turn left.', 'C': 'Turn right.'}
        self.assertEqual(parse_prediction('A. Going ahead.', choices), 'A')
        self.assertEqual(parse_prediction('B. Going ahead.', choices), 'B')
        self.assertNotEqual(parse_prediction('B. Going ahead.', choices), 'A')
        self.assertIsNone(parse_strict_prediction('A. Going ahead.', choices))
        self.assertEqual(parse_prediction('(B) Turn left.', choices), 'B')

    def test_ambiguous_or_unlabelled_outputs_remain_invalid(self):
        for text in ('', 'A or B', 'A. Going ahead. B. Turn left.',
                     'A. Going ahead or B', 'a. Going ahead. b. Turn left.',
                     'The answer is A', 'Going ahead.', 'Z. None'):
            with self.subTest(text=text):
                self.assertIsNone(parse_prediction(text, ['A', 'B', 'C']))

    def prepare_run(self, root, complete=True, tail=False):
        source = root/'original'
        source.mkdir()
        choices = {'A': 'Going ahead.', 'B': 'Turn left.', 'C': 'Turn right.'}
        samples = [dict(id=str(i), group_id=str(i), group_size=1, category='motion',
                        question='Motion?', choices=choices, answer='A',
                        images=[dict(camera='CAM_FRONT', path='not-needed.jpg')]) for i in range(2)]
        manifest = root/'manifest.json'
        manifest.write_text(json.dumps(dict(schema_version=1, samples=samples)), encoding='utf-8')
        (source/'run.json').write_text(json.dumps(dict(settings=dict(ratios=[.5]))), encoding='utf-8')
        rows = []
        for sample in samples[:2 if complete else 1]:
            for name in ('baseline', 'fastv_r0.5'):
                rows.append(dict(id=sample['id'], name=name, group_id=sample['group_id'],
                                 group_size=1, category='motion', choices=choices, ground_truth='A',
                                 answer='B. Going ahead.' if sample['id']=='0' else 'A. Going ahead.',
                                 prediction=None, correct=False,
                                 model_s=1.0, ttft_s=.5, end_to_end_s=1.1, preprocess_s=.1,
                                 peak_torch_allocated_GiB=1.0))
        (source/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows)
                                               + ('{"unfinished":' if tail else ''), encoding='utf-8')
        return source, manifest

    def test_offline_rescore_preserves_originals_and_timings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, manifest = self.prepare_run(root)
            original = (source/'predictions.jsonl').read_bytes()
            summary = rescore(source, manifest)
            self.assertTrue(summary['complete'])
            for score in summary['results'].values():
                self.assertEqual(score['accuracy'], .5)
                self.assertEqual(score['invalid_answers'], 0)
                self.assertEqual(score['strict_letter_only_compliance_rate'], 0)
            self.assertEqual((source/'predictions.jsonl').read_bytes(), original)
            new = [json.loads(line) for line in (root/'original_rescored/predictions.jsonl').read_text().splitlines()]
            self.assertEqual([r['model_s'] for r in new], [1.0]*4)
            self.assertEqual([r['correct'] for r in new], [False,False,True,True])
            with self.assertRaises(FileExistsError):
                rescore(source, manifest)

    def test_partial_run_stays_incomplete_and_torn_tail_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, manifest = self.prepare_run(Path(tmp), complete=False, tail=True)
            summary = rescore(source, manifest)
            self.assertFalse(summary['complete'])
            self.assertTrue(summary['truncated_final_record_skipped'])
            self.assertEqual(summary['results']['baseline']['n'], 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
