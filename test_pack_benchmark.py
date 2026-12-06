"""Portable subset packaging tests; no model downloads or ML dependencies."""
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

from pack_benchmark import find_item, pack, relative_media_path


def annotations(root):
    row = dict(question='What is the motion of <c1,CAM_FRONT,0.5,0.5>? Please select the correct answer from the following options: A. Moving. B. Stopped.',
               answer='A', question_type='perception',
               image_path={'CAM_FRONT': 'data/nuscenes/samples/CAM_FRONT/needed.jpg'})
    path = root/'annotations.json'
    path.write_text(json.dumps([row, dict(row)]), encoding='utf-8')
    return path


class BundleChecks(unittest.TestCase):
    def check_bundle(self, source, root, questions):
        output = root/'pilot.zip'
        info = pack(source, questions, 'drivebench', output, limit=2)
        self.assertEqual(info['questions'], 2)
        self.assertEqual(info['media_files'], 1)  # shared media copied only once
        with zipfile.ZipFile(output) as archive:
            self.assertEqual(set(archive.namelist()), {
                'pilot/manifest.json', 'pilot/data/nuscenes/samples/CAM_FRONT/needed.jpg'})
            manifest = json.loads(archive.read('pilot/manifest.json'))
            self.assertEqual(manifest['media_root'], '.')
            archive.extractall(root/'moved')
        result = subprocess.run([sys.executable, 'benchmark_driving.py',
                                 '--manifest', str(root/'moved/pilot/manifest.json'),
                                 '--output', str(root/'results'), '--validate-only'],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((root/'results').exists())
        with self.assertRaises(FileExistsError):
            pack(source, questions, 'drivebench', output, limit=2)

    def test_folder_bundle_is_portable_and_deduplicated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'download/samples/CAM_FRONT'
            source.mkdir(parents=True)
            (source/'needed.jpg').write_bytes(b'image bytes')
            (source/'unused.jpg').write_bytes(b'not copied')
            self.check_bundle(root/'download', root, annotations(root))
            self.assertTrue((source/'unused.jpg').exists())

    def test_zip_bundle_copies_only_selected_members(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'full.zip'
            with zipfile.ZipFile(source, 'w') as archive:
                archive.writestr('wrapper/samples/CAM_FRONT/needed.jpg', b'image bytes')
                archive.writestr('wrapper/samples/CAM_FRONT/unused.jpg', b'not copied')
            self.check_bundle(source, root, annotations(root))

    def test_tar_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'full.tar'
            with tarfile.open(source, 'w') as archive:
                item = tarfile.TarInfo('samples/CAM_FRONT/needed.jpg')
                item.size = 11
                archive.addfile(item, io.BytesIO(b'image bytes'))
            self.check_bundle(source, root, annotations(root))

    def test_missing_media_and_ambiguous_names_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'empty'
            source.mkdir()
            with self.assertRaises(FileNotFoundError):
                pack(source, annotations(root), 'drivebench', root/'pilot.zip')
            self.assertFalse((root/'pilot.zip').exists())
        with self.assertRaises(ValueError):
            find_item('CAM_FRONT/a.jpg', {'a.jpg': ['v1/CAM_FRONT/a.jpg', 'v2/CAM_FRONT/a.jpg']})

    def test_rejects_unsafe_destinations(self):
        for value in ('../a.jpg', '/a.jpg', 'C:\\data\\a.jpg', 'a/../../b.jpg'):
            with self.assertRaises(ValueError):
                relative_media_path(value)


if __name__ == '__main__':
    unittest.main(verbosity=2)
