# jsample-cli

Pull a fixed-size sample out of a JSONL dataset and split it into named
buckets without wrecking the label mix. Seeded, so two runs on the same file
hand back the same rows in the same order.

## Quick start

python jsample.py data.jsonl --n 500 --seed 42 --split train:0.8,val:0.2 --out-dir runs/s1

## Flags

| Flag | Default | Notes |
| --- | --- | --- |
| `source` | required | input `.jsonl` file, one JSON object per line |
| `--n` | `0` | records to keep; `0` keeps everything |
| `--seed` | `0` | seeds the reservoir draw and the split shuffle |
| `--label-field` | `label` | key used for the balance report |
| `--split` | off | `name:ratio` pairs, comma separated, ratios normalised |
| `--out-dir` | `out` | where `<bucket>.jsonl` files land |
| `--manifest` | off | sqlite file that gains one row per run |
| `--quiet` | off | drop the report and the per-bucket lines |

Exit codes: `0` clean run, `2` bad arguments or unreadable input.

## Sample run

$ python jsample.py data.jsonl --n 500 --seed 42 --split train:0.8,val:0.2
scanned 4820 records, kept 500
  positive            264   52.8%
  negative            231   46.2%
  <missing>             5
wrote train: 400 records -> out/train.jsonl
wrote val: 100 records -> out/val.jsonl

## Split rules

- Buckets are filled in the order written on the command line; the last one
takes whatever is left over.
- Ratios do not have to sum to one, they get normalised before use.
- The shuffle uses the same `--seed`, so a re-run reproduces bucket membership.

## Manifest

`--manifest runs.db` appends one row per invocation: source path, seed,
requested size, kept size, and the bucket counts as JSON. Handy when you want
to know which sample a fine-tune actually saw.

## Limits

- The whole file is read into memory before sampling; fine for eval sets, not
for multi-gigabyte dumps.
- `--n 0` means keep everything, so pair it with `--split` if you still want
buckets.
- Blank lines are skipped, malformed lines abort the run with the line number.

## Tests

python -m unittest discover -s tests -v
