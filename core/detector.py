
"""MorphMark CPU watermark detector.

Based on the official MarkLLM implementation.
Does not load a language model.
"""

import sys
from pathlib import Path

from transformers import AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MARKLLM_ROOT = PROJECT_ROOT / "third_party" / "MarkLLM"

# Allow importing the official MarkLLM source.
sys.path.insert(0, str(MARKLLM_ROOT))

from utils.transformers_config import TransformersConfig
from watermark.morphmark.morphmark import MorphMark


class MorphMarkDetector:
    def __init__(self):
        tokenizer_path = PROJECT_ROOT / "assets" / "opt_tokenizer"
        config_path = MARKLLM_ROOT / "config" / "MorphMark.json"

        # Load only the tokenizer, never the OPT model weights.
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(tokenizer_path),
            local_files_only=True,
            use_fast=True
        )

        # The detector operates exclusively on CPU.
        transformers_config = TransformersConfig(
            model=None,
            tokenizer=self.tokenizer,
            device="cpu"
        )

        self.watermark = MorphMark(
            algorithm_config=str(config_path),
            transformers_config=transformers_config
        )

    def detect(self, text: str) -> dict:
        if not text or not text.strip():
            raise ValueError("检测文本不能为空。")

        token_ids = self.tokenizer.encode(
            text,
            add_special_tokens=False
        )

        prefix_length = self.watermark.config.prefix_length

        if len(token_ids) <= prefix_length:
            raise ValueError(
                f"文本太短，至少需要{prefix_length + 1}个Token。"
            )

        # Run the original MorphMark detection algorithm.
        result = self.watermark.detect_watermark(
            text,
            return_dict=True
        )

        return {
            "is_watermarked": bool(result["is_watermarked"]),
            "z_score": float(result["score"]),
            "threshold": float(self.watermark.config.z_threshold),
            "total_tokens": len(token_ids),
            "scored_tokens": len(token_ids) - prefix_length
        }


if __name__ == "__main__":
    detector = MorphMarkDetector()

    sample = (
        "Artificial intelligence has become an important "
        "part of modern scientific research and education. "
        "Researchers continue to explore new methods for "
        "understanding and evaluating language models."
    )

    print(detector.detect(sample))
