"""Build a training manifest that cannot leak the fixed evaluation set.

Experiment A trains on a 4x larger Aguvis sample, but the evaluation protocol
requires the *same* Aguvis held-out set that Base and M1-small were scored on
(``data/aguvis_grounding/validation.jsonl``, 309 samples / 162 screenshots).

Those 162 screenshots all came from shard 0, which the larger dataset also
includes - and because the larger run re-shuffles and re-splits screenshots,
roughly 5/6 of them land in the new training split. Training on them would
inflate the Aguvis number and make the Base / M1-small / M1.6-large comparison
meaningless.

Screenshots cannot be matched by ``original_id``: that id is a *global* counter
over a shuffled row list, so its value changes with the shard count. They are
therefore matched by image content (md5), which is exact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

logger = logging.getLogger("build_train_noleak")


def md5_of(path: str, cache: dict) -> str:
    if path not in cache:
        digest = hashlib.md5()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        cache[path] = digest.hexdigest()
    return cache[path]


def read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--held-out-manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cache: dict = {}

    def images(manifest):
        root = os.path.dirname(os.path.abspath(manifest))
        for record in read_jsonl(manifest):
            image = record["image"]
            yield os.path.normpath(
                image if os.path.isabs(image) else os.path.join(root, image)
            )

    held_out_hashes = {md5_of(p, cache) for p in images(args.held_out_manifest)}
    logger.info("held-out set: %d distinct screenshot hashes", len(held_out_hashes))

    root = os.path.dirname(os.path.abspath(args.train_manifest))
    kept, dropped, leaked_shots = [], 0, set()
    for record in read_jsonl(args.train_manifest):
        image = record["image"]
        path = os.path.normpath(
            image if os.path.isabs(image) else os.path.join(root, image)
        )
        digest = md5_of(path, cache)
        if digest in held_out_hashes:
            dropped += 1
            leaked_shots.add(digest)
            continue
        kept.append(record)

    logger.info(
        "train: kept %d, dropped %d samples across %d leaked screenshots",
        len(kept), dropped, len(leaked_shots),
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        for record in kept:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.info("wrote %s", args.output)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raise SystemExit(main())
