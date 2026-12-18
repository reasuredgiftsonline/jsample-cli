import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jsample import build_parser


class LimitAliasTest(unittest.TestCase):
    def test_limit_matches_n(self):
        parser = build_parser()
        short = parser.parse_args(['data.jsonl', '--n', '25'])
        long = parser.parse_args(['data.jsonl', '--limit', '25'])
        self.assertEqual(short.n, 25)
        self.assertEqual(long.n, short.n)

    def test_default_is_keep_all(self):
        parser = build_parser()
        self.assertEqual(parser.parse_args(['data.jsonl']).n, 0)


if __name__ == '__main__':
    unittest.main()
