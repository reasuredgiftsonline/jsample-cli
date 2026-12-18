"""Sample and split JSONL datasets with a reproducible seed."""

import argparse
import json
import random
import sqlite3
import sys
from collections import Counter
from pathlib import Path

DEFAULT_SPLIT = 'train:0.8,val:0.1,test:0.1'


class SampleError(Exception):
    '''Raised when the input file or the arguments cannot be processed.'''


def read_jsonl(path):
    '''Yield decoded records, skipping blank lines.'''
    with path.open('r', encoding='utf-8') as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SampleError(f'{path}:{lineno}: {exc.msg}') from exc
            if not isinstance(record, dict):
                raise SampleError(f'{path}:{lineno}: expected a JSON object')
            yield record


def reservoir_sample(records, n, seed):
    '''Keep at most n records; a non-positive n keeps the whole stream.'''
    if n <= 0:
        return list(records)
    rng = random.Random(seed)
    picked = []
    for index, record in enumerate(records):
        if index < n:
            picked.append(record)
            continue
        slot = rng.randint(0, index)
        if slot < n:
            picked[slot] = record
    return picked


def parse_split(spec):
    '''Turn "train:0.8,val:0.2" into normalised (name, ratio) pairs.'''
    parts = []
    for chunk in spec.split(','):
        chunk = chunk.strip()
        if not chunk:
            continue
        name, sep, ratio = chunk.partition(':')
        name = name.strip()
        if not sep or not name:
            raise SampleError(f'bad split segment: {chunk!r}')
        try:
            value = float(ratio)
        except ValueError as exc:
            raise SampleError(f'bad split ratio: {chunk!r}') from exc
        if value <= 0:
            raise SampleError(f'split ratio must be positive: {chunk!r}')
        parts.append((name, value))
    if not parts:
        raise SampleError('split spec is empty')
    total = sum(value for _, value in parts)
    return [(name, value / total) for name, value in parts]


def split_records(records, split, seed):
    '''Shuffle once and hand out contiguous slices to each bucket.'''
    rng = random.Random(seed)
    order = list(range(len(records)))
    rng.shuffle(order)
    buckets = {name: [] for name, _ in split}
    total = len(order)
    cursor = 0
    for position, (name, ratio) in enumerate(split):
        if position == len(split) - 1:
            stop = total
        else:
            stop = min(cursor + int(total * ratio), total)
        for index in order[cursor:stop]:
            buckets[name].append(records[index])
        cursor = stop
    return buckets


def label_balance(records, field):
    '''Count values for field, plus records that never had the key.'''
    counter = Counter()
    missing = 0
    for record in records:
        if field in record:
            counter[str(record[field])] += 1
        else:
            missing += 1
    return counter, missing


def format_report(total, kept, counter, missing):
    '''Render the human-readable balance summary.'''
    lines = [f'scanned {total} records, kept {kept}']
    for label, count in sorted(counter.items(), key=lambda item: (-item[1], item[0])):
        share = count / kept if kept else 0.0
        lines.append(f'  {label:<16} {count:>6}  {share:6.1%}')
    if missing:
        lines.append(f'  {"<missing>":<16} {missing:>6}')
    return '\n'.join(lines)


def write_jsonl(path, records):
    '''Write records as JSONL, creating parent directories as needed.'''
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
    return path


def record_run(path, source, seed, requested, kept, splits):
    '''Append one row describing this run to a sqlite manifest.'''
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(splits, sort_keys=True)
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            'CREATE TABLE IF NOT EXISTS runs ('
            'id INTEGER PRIMARY KEY AUTOINCREMENT, '
            'source TEXT NOT NULL, '
            'seed INTEGER NOT NULL, '
            'requested INTEGER NOT NULL, '
            'kept INTEGER NOT NULL, '
            'splits TEXT NOT NULL)'
        )
        conn.execute(
            'INSERT INTO runs (source, seed, requested, kept, splits)'
            ' VALUES (?, ?, ?, ?, ?)',
            (source, seed, requested, kept, payload),
        )
        conn.commit()
    finally:
        conn.close()


def build_parser():
    '''Build the argparse front end.'''
    parser = argparse.ArgumentParser(
        prog='jsample',
        description='Sample and split a JSONL dataset with a fixed seed.',
    )
    parser.add_argument('source', type=Path, help='input .jsonl file')
    parser.add_argument(
        '--n', '--limit', dest='n', type=int, default=0,
        help='records to keep, 0 keeps all',
    )
    parser.add_argument('--seed', type=int, default=0, help='seed for draw and shuffle')
    parser.add_argument('--label-field', default='label', help='key for the balance report')
    parser.add_argument('--split', default='', help='name:ratio pairs, comma separated')
    parser.add_argument('--out-dir', type=Path, default=Path('out'), help='bucket output dir')
    parser.add_argument('--manifest', type=Path, default=None, help='sqlite run log')
    parser.add_argument('--quiet', action='store_true', help='suppress the report')
    return parser


def main(argv=None):
    '''Entry point; returns a process exit code.'''
    args = build_parser().parse_args(argv)
    if args.n < 0:
        print('jsample: --n must be zero or greater', file=sys.stderr)
        return 2
    try:
        records = list(read_jsonl(args.source))
        kept = reservoir_sample(records, args.n, args.seed)
        counter, missing = label_balance(kept, args.label_field)
        buckets = {}
        if args.split:
            buckets = split_records(kept, parse_split(args.split), args.seed)
        for name, chunk in buckets.items():
            write_jsonl(args.out_dir / f'{name}.jsonl', chunk)
        if args.manifest is not None:
            record_run(
                args.manifest,
                str(args.source),
                args.seed,
                args.n,
                len(kept),
                {name: len(chunk) for name, chunk in buckets.items()},
            )
    except (SampleError, OSError) as exc:
        print(f'jsample: {exc}', file=sys.stderr)
        return 2
    if not args.quiet:
        print(format_report(len(records), len(kept), counter, missing))
        for name, chunk in buckets.items():
            print(f'wrote {name}: {len(chunk)} records -> {args.out_dir / (name + ".jsonl")}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
