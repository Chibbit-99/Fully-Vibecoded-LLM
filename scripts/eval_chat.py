"""Score a published Spore checkpoint on the SFT holdout with greedy decoding.

Each question gets its corpus-supplied context, so this measures answer
generation given evidence. Exact match compares the entire stripped reply.
"""

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tinyllm.numpy_engine import NumpyGPT
from tinyllm.sft import END, load_qa, render_prompt


def word_f1(reply, reference):
    predicted = Counter(re.findall(r"\w+", reply.casefold()))
    target = Counter(re.findall(r"\w+", reference.casefold()))
    shared = sum((predicted & target).values())
    return 2 * shared / max(1, predicted.total() + target.total())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "data/spore/qa.jsonl")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--kinds", nargs="+", help="restrict evaluation to these QA kinds")
    args = parser.parse_args()
    model = NumpyGPT.from_checkpoint(args.checkpoint)
    records = load_qa(args.data)

    def key(rec):
        return rec["user"], rec.get("context", ""), rec["assistant"]

    # Match load_chat() and exclude repeated triples across the split.
    train = {key(rec) for i, rec in enumerate(records) if i % 10}
    held = {key(rec): rec for rec in records[::10] if key(rec) not in train}
    if args.kinds:
        held = {k: r for k, r in held.items() if r.get("kind") in args.kinds}
    if not 0 < args.count <= len(held):
        parser.error(f"--count must be between 1 and {len(held)}")
    sample = random.Random(42).sample(list(held.values()), args.count)
    exact = starts_correctly = ended = 0
    f1 = 0.0
    for rec in sample:
        prompt = render_prompt(rec["user"], rec.get("context", ""))
        ids = model.tokenizer.encode(prompt)
        if len(ids) + 96 > model.config.block_size:
            raise ValueError("evaluation prompt leaves too little room for a full reply")
        result = model.generate(ids, max_new_tokens=96, temperature=0,
                                stop_tokens={model.tokenizer.encode_special(END)})
        reply = result["text"].strip()
        reference = rec["assistant"].strip()
        exact += reply == reference
        starts_correctly += reply.startswith(reference)
        ended += result["finish_reason"] == "stop"
        f1 += word_f1(reply, reference)
    print(json.dumps({
        "questions": len(sample),
        "exact_matches": exact,
        "reference_prefixes": starts_correctly,
        "word_f1": round(f1 / len(sample), 4),
        "end_markers": ended,
    }))


if __name__ == "__main__":
    main()
