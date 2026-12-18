#!/usr/bin/env python3
"""A broken photo is skipped (and retried next run) without ending the run; state files are replaced whole."""
import argparse, os, pickle, sys, tempfile, unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import faceoff


class FaceOffTests(unittest.TestCase):
    def test_broken_photo_is_skipped_and_not_marked_processed(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.mkdir(os.path.join(tmp, 'src'))
            os.mkdir(os.path.join(tmp, 'out'))
            with open(os.path.join(tmp, 'src', 'broken.jpg'), 'w') as f:
                f.write('not a jpeg')
            cwd = os.getcwd()
            os.chdir(tmp)
            try:
                opts = argparse.Namespace(source='src', target='out', recursive=True, ignore=True, alone=False)
                face_off = faceoff.FaceOff(opts)
                face_off.run(opts)
            finally:
                os.chdir(cwd)
            self.assertEqual(face_off.processed_files, [])
            self.assertEqual(os.listdir(os.path.join(tmp, 'out')), [])

    def test_save_pkl_leaves_no_temporary_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            name = os.path.join(tmp, 'state.pkl')
            faceoff.save_pkl(name, ['old'])
            faceoff.save_pkl(name, ['new'])
            with open(name, 'rb') as f:
                self.assertEqual(pickle.load(f), ['new'])
            self.assertEqual(os.listdir(tmp), ['state.pkl'])


if __name__ == '__main__':
    unittest.main()
