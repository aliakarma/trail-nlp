"""Character-level noise augmentation pipeline for Saraiki text.

Implements the noise injection described in Section 4.3 of the paper:
transpositions, substitutions, insertions, and OCR-style confusions,
each applied independently with probability ``p_per_char``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Optional

from trail.utils.logging import get_logger

logger = get_logger(__name__)

# Default per-character perturbation probability (paper Section 4.3)
DEFAULT_NOISE_PROB: float = 0.05

# Built-in Saraiki/Arabic-script OCR confusion table (subset)
# Maps a Unicode character to a list of visually similar confusables.
_BUILTIN_OCR_TABLE: dict[str, list[str]] = {
    "\u0627": ["\u0622", "\u0625", "\u0623"],   # ا → آ أ إ
    "\u06be": ["\u0647"],                        # ھ → ه
    "\u06cc": ["\u06d2", "\u0649"],              # ی → ے ى
    "\u0646": ["\u06ba"],                        # ن → ں
    "\u0648": ["\u06c4"],                        # و → ۄ
    "\u06a9": ["\u06aa", "\u0643"],              # ک → ڪ ك
    "\u06af": ["\u06b3", "\u0773"],              # گ → ڳ ݳ
    "\u062f": ["\u0688"],                        # د → ڈ
    "\u0632": ["\u0691"],                        # ز → ڑ
    "\u0628": ["\u067e"],                        # ب → پ
}


class CharacterNoisePipeline:
    """Applies character-level noise to a text string.

    Operations applied independently with probability ``p_per_char``:

    1. **Transposition**: swap the character with the next one.
    2. **Substitution**: replace with a random Unicode character in the
       same script block.
    3. **Insertion**: insert a random character before the current one.
    4. **OCR confusion**: replace with a visually similar character from
       the confusion table.

    Args:
        p_per_char: Per-character perturbation probability. Default 0.05.
        ocr_confusion_path: Path to a JSON file mapping characters to their
            OCR confusables. If ``None``, uses the built-in Saraiki table.
        seed: Random seed for reproducibility. If ``None``, uses the global
            Python random state.

    Example::
        pipeline = CharacterNoisePipeline(p_per_char=0.05, seed=42)
        noisy = pipeline("سرائیکی متن")
        print(noisy)
    """

    def __init__(
        self,
        p_per_char: float = DEFAULT_NOISE_PROB,
        ocr_confusion_path: Optional[Path] = None,
        seed: Optional[int] = None,
    ) -> None:
        if not (0.0 <= p_per_char <= 1.0):
            raise ValueError(
                f"p_per_char must be in [0, 1], got {p_per_char}."
            )
        self.p_per_char = p_per_char
        self._rng = random.Random(seed)

        if ocr_confusion_path is not None:
            ocr_path = Path(ocr_confusion_path)
            if not ocr_path.exists():
                raise FileNotFoundError(
                    f"OCR confusion table not found: {ocr_path}"
                )
            with ocr_path.open("r", encoding="utf-8") as fh:
                raw: dict[str, list[str]] = json.load(fh)
            self._ocr_table = raw
            logger.debug("Loaded OCR confusion table from '%s'.", ocr_path)
        else:
            self._ocr_table = _BUILTIN_OCR_TABLE

    def __call__(self, text: str) -> str:
        """Apply noise to ``text`` and return the perturbed string.

        Args:
            text: Input text string.

        Returns:
            Noise-augmented text. If ``text`` is empty, returns ``text``
            unchanged.
        """
        if not text:
            return text

        chars = list(text)
        result: list[str] = []
        i = 0

        while i < len(chars):
            ch = chars[i]

            # Each operation fires independently
            if self._rng.random() < self.p_per_char:
                op = self._rng.choice(["transpose", "substitute", "insert", "ocr"])

                if op == "transpose" and i + 1 < len(chars):
                    result.append(chars[i + 1])
                    result.append(ch)
                    i += 2
                    continue

                if op == "substitute":
                    result.append(self._random_char_nearby(ch))
                    i += 1
                    continue

                if op == "insert":
                    result.append(self._random_char_nearby(ch))
                    result.append(ch)
                    i += 1
                    continue

                if op == "ocr" and ch in self._ocr_table:
                    confusables = self._ocr_table[ch]
                    result.append(self._rng.choice(confusables))
                    i += 1
                    continue

            result.append(ch)
            i += 1

        return "".join(result)

    def _random_char_nearby(self, ch: str) -> str:
        """Return a random Unicode character near ``ch`` in code-point space.

        Stays within ±50 code points to preserve approximate script identity.

        Args:
            ch: Reference character.

        Returns:
            A random nearby character.
        """
        cp = ord(ch)
        delta = self._rng.randint(-50, 50)
        new_cp = max(0x0020, cp + delta)   # avoid control characters
        return chr(new_cp)
