#!/usr/bin/env python
"""Which pages of an existing page list are uncorrected recogniser output?

``materialize`` leaves such pages out since 16.12.2026. Lists and page sets
written before still hold them; this reads the PageXML they name, reports the
count and, with ``--out``, writes the list without them plus a record of what was
dropped. The input is never changed: it is what a published number was measured on.

    scripts/check_gt_provenance.py <job>/data/split/pages_val.lst --out <new dir>

Pages that name no recogniser are kept and counted as unknown, see
:func:`atr_training.pagexml.recognition`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from atr_training.pagexml import recognition  # noqa: E402


def check(lst: Path, workers: int = 16) -> dict:
    pages = [line.strip() for line in lst.read_text(encoding="utf-8").splitlines() if line.strip()]
    with ThreadPoolExecutor(workers) as pool:  # the share answers one file at a time slowly
        runs = list(pool.map(lambda p: recognition(Path(p).read_text(encoding="utf-8")), pages))
    untouched = [(p, r.model) for p, r in zip(pages, runs) if r is not None and r.untouched]
    return {"list": str(lst), "pages": len(pages), "untouched": len(untouched),
            "edited": sum(r is not None and not r.untouched for r in runs),
            "unknown": sum(r is None for r in runs),
            "models": dict(Counter(m for _, m in untouched).most_common()),
            "dropped": [p for p, _ in untouched]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lists", type=Path, nargs="+", help="page lists, one PageXML path per line")
    ap.add_argument("--out", type=Path, help="directory for the cleaned lists and the records")
    args = ap.parse_args(argv)
    for lst in args.lists:
        record = check(lst)
        print(f"{lst}: {record['untouched']} of {record['pages']} pages are uncorrected "
              f"recogniser output, {record['edited']} were saved later, "
              f"{record['unknown']} name no recogniser  {record['models']}", flush=True)
        if args.out is None:
            continue
        target = args.out / lst.name
        if target.exists():
            raise SystemExit(f"{target} exists: choose another --out")
        args.out.mkdir(parents=True, exist_ok=True)
        dropped = set(record["dropped"])
        keep = [p for p in lst.read_text(encoding="utf-8").splitlines()
                if p.strip() and p.strip() not in dropped]
        target.write_text("".join(f"{p}\n" for p in keep), encoding="utf-8")
        target.with_suffix(".provenance.json").write_text(
            json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
