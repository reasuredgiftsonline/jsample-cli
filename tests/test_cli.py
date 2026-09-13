import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jsample import main


def write_dataset(path, count):
    labels = ['positive', 'negative', 'neutral']
    with path.open('w', encoding='utf-8') as handle:
        for index in range(count):
            record = {'id': index, 'label': labels[index % len(labels)]}
            handle.write(json.dumps(record) + '\n')


class CliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / 'data.jsonl'
        write_dataset(self.source, 60)
        self.out = self.root / 'runs'
        self.db = self.root / 'runs.db'

    def tearDown(self):
        self.tmp.cleanup()

    def test_sampled_buckets_cover_requested_size(self):
        code = main([
            str(self.source),
            '--n', '30',
            '--seed', '42',
            '--split', 'train:0.8,val:0.2',
            '--out-dir', str(self.out),
            '--quiet',
        ])
        self.assertEqual(code, 0)
        train = (self.out / 'train.jsonl').read_text(encoding='utf-8').splitlines()
        val = (self.out / 'val.jsonl').read_text(encoding='utf-8').splitlines()
        self.assertEqual(len(train), 24)
        self.assertEqual(len(val), 6)

    def test_runs_are_reproducible(self):
        args = [
            str(self.source), '--n', '12', '--seed', '7',
            '--out-dir', str(self.out), '--quiet',
        ]
        main(args)
        first = (self.out / 'out.jsonl').exists()
        self.assertFalse(first)
        main([
            str(self.source), '--n', '12', '--seed', '7',
            '--split', 'all:1', '--out-dir', str(self.out), '--quiet',
        ])
        once = (self.out / 'all.jsonl').read_text(encoding='utf-8')
        main([
            str(self.source), '--n', '12', '--seed', '7',
            '--split', 'all:1', '--out-dir', str(self.out), '--quiet',
        ])
        twice = (self.out / 'all.jsonl').read_text(encoding='utf-8')
        self.assertEqual(once, twice)

    def test_manifest_gains_one_row_per_run(self):
        args = [
            str(self.source), '--n', '10', '--seed', '3',
            '--split', 'train:0.5,val:0.5', '--out-dir', str(self.out),
            '--manifest', str(self.db), '--quiet',
        ]
        self.assertEqual(main(args), 0)
        self.assertEqual(main(args), 0)
        conn = sqlite3.connect(str(self.db))
        try:
            rows = conn.execute('SELECT requested, kept, splits FROM runs').fetchall()
        finally:
            conn.close()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0][0], 10)
        self.assertEqual(rows[0][1], 10)
        self.assertIn('train', rows[0][2])

    def test_negative_n_exits_two(self):
        self.assertEqual(main([str(self.source), '--n', '-2']), 2)

    def test_missing_file_exits_two(self):
        self.assertEqual(main([str(self.root / 'nope.jsonl'), '--quiet']), 2)

    def test_bad_split_exits_two(self):
        code = main([
            str(self.source), '--split', 'train:x',
            '--out-dir', str(self.out), '--quiet',
        ])
        self.assertEqual(code, 2)


if __name__ == '__main__':
    unittest.main()
