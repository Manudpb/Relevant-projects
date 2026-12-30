"""Build the JSONL file used to fine-tune GPT-4o mini on the bias task.

The OpenAI fine-tuning API expects one chat-completion example per line. This
script turns any of the label-aggregation strategies into that format, so the
GPT arm of the experiments uses exactly the same labels as the BERT arm.

Usage::

    python tools/prepare_gpt_finetune.py \
        --lim data/Sora_LREC2020_biasedsentences.csv \
        --aggregation prioritise-preknow \
        --output gpt_train.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from news_bias.data import AGGREGATIONS, CLASS_NAMES, load_lim_dataset  # noqa: E402

SYSTEM_PROMPT = (
    "You are a helpful assistant that classifies the news article into one of the "
    "following classes based on its text content: "
    "['Neutral', 'Slightly biased', 'Biased', 'Very biased'] "
    "and lists the class at the end of your response."
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lim", type=Path, required=True, help="Path to the Lim et al. CSV.")
    parser.add_argument(
        "--aggregation",
        choices=sorted(AGGREGATIONS),
        default="prioritise-preknow",
        help="Label aggregation strategy to use.",
    )
    parser.add_argument("--output", type=Path, default=Path("gpt_train.jsonl"))
    args = parser.parse_args(argv)

    data = AGGREGATIONS[args.aggregation](load_lim_dataset(args.lim))

    with args.output.open("w", encoding="utf-8") as handle:
        for text, label in zip(data.texts, data.labels, strict=True):
            example = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": str(text)},
                    {"role": "assistant", "content": CLASS_NAMES[int(label)]},
                ]
            }
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")

    print(f"Wrote {len(data)} examples to {args.output}")
    print(
        "Note: the moderation system rejected some articles in the reported runs "
        "because of sensitive wording; check the upload response for skipped rows."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
