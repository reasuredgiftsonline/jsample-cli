import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jsample import (
    SampleError,
    format_report,
    label_balance,
    parse_split,
    read_jsonl,
    reservoir_sample,
    split_records,
)


class ReservoirSampleTest(unittest.TestCase):
    def test_short_input_survives_whole(self):
        records = [{'id': i} for i in range(4)]
        self.assertEqual(reservoir_sample(records, 10, 7), records)

    def test_zero_keeps_everything(self):
        records = [{'id': i} for i in range(5)]
        self.assertEqual(len(reservoir_sample(records, 0, 1)), 5)

    def test_same_seed_same_sample(self):
        records = [{'id': i} for i in range(200)]
        first = reservoir_sample(records, 20, 42)
        second = reservoir_sample(records, 20, 42)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 20)

    def test_different_seed_moves_sample(self):
        records = [{'id': i} for i in range(200)]
        self.assertNotEqual(
            reservoir_sample(records, 20, 1),
            reservoir_sample(records, 20, 2),
        )


class ParseSplitTest(unittest.TestCase):
    def test_ratios_are_normalised(self):
        split = parse_split('train:3,val:1')
        self.assertAlmostEqual(sum(ratio for _, ratio in split), 1.0)
        self.assertEqual([name for name, _ in split], ['train', 'val'])

    def test_negative_ratio_is_rejected(self):
        with self.assertRaises(SampleError):
            parse_split('train:-1')

    def test_missing_colon_is_rejected(self):
        with self.assertRaises(SampleError):
            parse_split('train')


class SplitRecordsTest(unittest.TestCase):
    def setUp(self):
        self.records = [{'id': i} for i in range(50)]
        self.split = [('train', 0.8), ('val', 0.2)]

    def test_buckets_partition_the_sample(self):
        buckets = split_records(self.records, self.split, 11)
        ids = [row['id'] for chunk in buckets.values() for row in chunk]
        self.assertEqual(sorted(ids), list(range(50)))

    def test_last_bucket_takes_the_remainder(self):
        buckets = split_records(self.records, self.split, 11)
        self.assertEqual(len(buckets['train']), 40)
        self.assertEqual(len(buckets['val']), 10)

    def test_seed_is_reproducible(self):
        first = split_records(self.records, self.split, 5)
        second = split_records(self.records, self.split, 5)
        self.assertEqual(first['train'], second['train'])


class LabelBalanceTest(unittest.TestCase):
    def test_counts_and_missing(self):
        records = [{'label': 'a'}, {'label': 'a'}, {'label': 'b'}, {'text': 'x'}]
        counter, missing = label_balance(records, 'label')
        self.assertEqual(counter['a'], 2)
        self.assertEqual(counter['b'], 1)
        self.assertEqual(missing, 1)

    def test_report_mentions_labels(self):
        counter, missing = label_balance([{'label': 'a'}, {'label': 'b'}], 'label')
        report = format_report(2, 2, counter, missing)
        self.assertIn('scanned 2 records', report)
        self.assertIn('a', report)
        self.assertIn('%', report)


class ReadJsonlTest(unittest.TestCase):
    def test_blank_lines_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'data.jsonl'
            path.write_text('{"id": 1}\n\n{"id": 2}\n', encoding='utf-8')
            self.assertEqual(len(list(read_jsonl(path))), 2)

    def test_broken_line_reports_position(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'bad.jsonl'
            path.write_text('{"id": 1}\n{oops}\n', encoding='utf-8')
            with self.assertRaises(SampleError) as caught:
                list(read_jsonl(path))
            self.assertIn('bad.jsonl:2', str(caught.exception))

    def test_non_object_line_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'list.jsonl'
            path.write_text(json.dumps([1, 2]) + '\n', encoding='utf-8')
            with self.assertRaises(SampleError):
                list(read_jsonl(path))


if __name__ == '__main__':
    unittest.main()
