"""Sample and split JSONL datasets with a reproducible seed."""

import json
import random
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
