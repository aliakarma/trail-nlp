"""Download and preprocess all datasets used in TRAIL experiments.

Usage::

    # Download all datasets
    python scripts/download_data.py --all

    # Download specific datasets
    python scripts/download_data.py --dataset sst2 paws_x

    # Specify output directory
    python scripts/download_data.py --all --output-dir /data/trail
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Callable, Optional

from trail.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_OUTPUT_DIR = Path("data/raw")
CHECKSUM_FILE = Path("data/raw/checksums.json")

# ── Dataset descriptors ───────────────────────────────────────────────────

DATASET_REGISTRY: dict[str, dict[str, object]] = {
    "sst2": {
        "description": "Stanford Sentiment Treebank v2 (binary sentiment, EN)",
        "licence": "Research only",
        "hf_id": "stanfordnlp/sst2",
        "size_train": 67349,
    },
    "paws_x": {
        "description": "PAWS-X cross-lingual paraphrase identification (7 languages)",
        "licence": "Apache 2.0",
        "hf_id": "google-research-datasets/paws-x",
        "size_train": 49401,
    },
    "multinli": {
        "description": "Multi-Genre NLI (3-class, EN)",
        "licence": "CC-BY 4.0",
        "hf_id": "nyu-mll/multi_nli",
        "size_train": 392702,
    },
    "xcopa": {
        "description": "Cross-lingual COPA (causal commonsense, 11 languages)",
        "licence": "CC-BY-SA 4.0",
        "hf_id": "cambridgeltl/xcopa",
        "size_test": 500,
    },
    "tydiqa": {
        "description": "TyDiQA Gold Passage (extractive QA, 11 languages)",
        "licence": "Apache 2.0",
        "hf_id": "google-research-datasets/tydiqa",
        "size_train": 18699,
    },
    "flores": {
        "description": "Flores-200 MT benchmark (200 languages, incl. Sindhi, Pashto)",
        "licence": "CC-BY-SA 4.0",
        "hf_id": "facebook/flores",
        "size_devtest": 1012,
    },
    "massive": {
        "description": "MASSIVE intent classification (51 languages)",
        "licence": "CC-BY 4.0",
        "hf_id": "AmazonScience/massive",
        "size_train": 11514,
    },
}


# ── Download functions ────────────────────────────────────────────────────


def _save_jsonl(records: list[dict], path: Path) -> None:
    """Write a list of dictionaries to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    logger.info("  Saved %d records → %s", len(records), path)


def _md5(path: Path) -> str:
    """Compute MD5 hex digest of a file."""
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_sst2(output_dir: Path) -> None:
    """Download SST-2 from HuggingFace Hub.

    Used for ECE regression tests (published ECE ≈ 0.04 for BERT).

    Args:
        output_dir: Root directory for raw data output.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("datasets library not installed. Run: pip install datasets")
        return

    logger.info("Downloading SST-2 ...")
    ds = load_dataset("stanfordnlp/sst2", trust_remote_code=False)

    for split_name, hf_split in [("train", "train"), ("dev", "validation")]:
        records = []
        for item in ds[hf_split]:
            records.append({
                "id": f"sst2_{split_name}_{item['idx']}",
                "text": item["sentence"],
                "label": int(item["label"]),
                "language": "en",
            })
        out_path = output_dir / "sst2" / f"{split_name}.jsonl"
        _save_jsonl(records, out_path)

    logger.info("SST-2 download complete.")


def download_paws_x(output_dir: Path) -> None:
    """Download PAWS-X for cross-lingual alignment testing.

    Downloads English and German subsets; parallel pairs are used to
    unit-test the :class:`~trail.losses.AlignmentLoss`.

    Args:
        output_dir: Root directory for raw data output.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("datasets library not installed.")
        return

    logger.info("Downloading PAWS-X (en + de) ...")
    for lang in ["en", "de"]:
        ds = load_dataset("google-research-datasets/paws-x", lang, trust_remote_code=False)
        for split_name, hf_split in [("train", "train"), ("dev", "validation"), ("test", "test")]:
            if hf_split not in ds:
                continue
            records = []
            for i, item in enumerate(ds[hf_split]):
                records.append({
                    "id": f"pawsx_{lang}_{split_name}_{i:05d}",
                    "sentence1": item["sentence1"],
                    "sentence2": item["sentence2"],
                    "label": int(item["label"]),
                    "language": lang,
                })
            out_path = output_dir / "paws_x" / lang / f"{split_name}.jsonl"
            _save_jsonl(records, out_path)

    logger.info("PAWS-X download complete.")


def download_multinli(output_dir: Path) -> None:
    """Download MultiNLI for calibration sanity checks.

    Args:
        output_dir: Root directory for raw data output.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("datasets library not installed.")
        return

    logger.info("Downloading MultiNLI ...")
    ds = load_dataset("nyu-mll/multi_nli", trust_remote_code=False)

    label_map = {0: "entailment", 1: "neutral", 2: "contradiction"}

    for split_name, hf_split in [
        ("train", "train"),
        ("dev_matched", "validation_matched"),
        ("dev_mismatched", "validation_mismatched"),
    ]:
        if hf_split not in ds:
            continue
        records = []
        for i, item in enumerate(ds[hf_split]):
            if item["label"] == -1:   # skip examples with no consensus label
                continue
            records.append({
                "id": f"multinli_{split_name}_{i:06d}",
                "premise": item["premise"],
                "hypothesis": item["hypothesis"],
                "label": int(item["label"]),
                "label_str": label_map[item["label"]],
                "genre": item.get("genre", ""),
                "language": "en",
            })
        out_path = output_dir / "multinli" / f"{split_name}.jsonl"
        _save_jsonl(records, out_path)

    logger.info("MultiNLI download complete.")


def download_xcopa(output_dir: Path) -> None:
    """Download XCOPA for low-resource generalisation tests.

    Downloads Swahili (sw) and Tamil (ta) as proxies for low-resource
    South Asian language evaluation.

    Args:
        output_dir: Root directory for raw data output.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("datasets library not installed.")
        return

    logger.info("Downloading XCOPA (sw, ta) ...")
    for lang in ["sw", "ta", "ht", "qu"]:
        try:
            ds = load_dataset("cambridgeltl/xcopa", lang, trust_remote_code=False)
        except Exception as exc:
            logger.warning("Could not download XCOPA/%s: %s", lang, exc)
            continue

        for split_name in ["test", "validation"]:
            if split_name not in ds:
                continue
            records = []
            for i, item in enumerate(ds[split_name]):
                records.append({
                    "id": f"xcopa_{lang}_{split_name}_{i:04d}",
                    "premise": item["premise"],
                    "choice1": item["choice1"],
                    "choice2": item["choice2"],
                    "label": int(item["label"]),
                    "language": lang,
                })
            out_path = output_dir / "xcopa" / lang / f"{split_name}.jsonl"
            _save_jsonl(records, out_path)

    logger.info("XCOPA download complete.")


def download_tydiqa(output_dir: Path) -> None:
    """Download TyDiQA-GoldP for QA pipeline testing.

    Args:
        output_dir: Root directory for raw data output.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("datasets library not installed.")
        return

    logger.info("Downloading TyDiQA (secondary_task / gold passage) ...")
    ds = load_dataset(
        "google-research-datasets/tydiqa",
        "secondary_task",
        trust_remote_code=False,
    )

    for split_name, hf_split in [("train", "train"), ("dev", "validation")]:
        if hf_split not in ds:
            continue
        records = []
        for i, item in enumerate(ds[hf_split]):
            answers = item.get("answers", {})
            records.append({
                "id": f"tydiqa_{split_name}_{i:06d}",
                "question": item["question"],
                "context": item["context"],
                "language": item.get("id", "unk").split("-")[0],
                "answers": {
                    "text": answers.get("text", []),
                    "answer_start": answers.get("answer_start", []),
                },
                "is_answerable": len(answers.get("text", [])) > 0,
            })
        out_path = output_dir / "tydiqa" / f"{split_name}.jsonl"
        _save_jsonl(records, out_path)

    logger.info("TyDiQA download complete.")


def download_flores(output_dir: Path) -> None:
    """Download Flores-200 for Sindhi and Pashto MT evaluation.

    Args:
        output_dir: Root directory for raw data output.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("datasets library not installed.")
        return

    logger.info("Downloading Flores-200 (Sindhi: snd_Arab, Pashto: pbt_Arab) ...")
    lang_map = {"sindhi": "snd_Arab", "pashto": "pbt_Arab"}

    for lang_name, flores_code in lang_map.items():
        try:
            ds = load_dataset("facebook/flores", flores_code, trust_remote_code=False)
        except Exception as exc:
            logger.warning("Could not download Flores/%s: %s", flores_code, exc)
            continue

        for split_name, hf_split in [("dev", "dev"), ("test", "devtest")]:
            if hf_split not in ds:
                continue
            records = []
            for i, item in enumerate(ds[hf_split]):
                records.append({
                    "id": f"flores_{lang_name}_{split_name}_{i:04d}",
                    "source": item.get("sentence", ""),
                    "target": item.get("sentence", ""),
                    "source_lang": "en",
                    "target_lang": lang_name,
                    "domain": item.get("domain", "general"),
                })
            out_path = output_dir / "flores" / lang_name / f"{split_name}.jsonl"
            _save_jsonl(records, out_path)

    logger.info("Flores-200 download complete.")


def download_massive(output_dir: Path) -> None:
    """Download MASSIVE (Urdu subset) for noise pipeline Unicode tests.

    Args:
        output_dir: Root directory for raw data output.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("datasets library not installed.")
        return

    logger.info("Downloading MASSIVE (ur-PK) ...")
    try:
        ds = load_dataset("AmazonScience/massive", "ur-PK", trust_remote_code=False)
    except Exception as exc:
        logger.warning("Could not download MASSIVE/ur-PK: %s", exc)
        return

    for split_name, hf_split in [
        ("train", "train"), ("dev", "validation"), ("test", "test")
    ]:
        if hf_split not in ds:
            continue
        records = []
        for i, item in enumerate(ds[hf_split]):
            records.append({
                "id": f"massive_ur_{split_name}_{i:06d}",
                "text": item["utt"],
                "intent": item.get("intent", ""),
                "label": int(item.get("intent_num", 0)),
                "language": "ur",
            })
        out_path = output_dir / "massive" / "ur_PK" / f"{split_name}.jsonl"
        _save_jsonl(records, out_path)

    logger.info("MASSIVE download complete.")


# ── Registry and dispatcher ───────────────────────────────────────────────

DOWNLOAD_FN_REGISTRY: dict[str, Callable[[Path], None]] = {
    "sst2": download_sst2,
    "paws_x": download_paws_x,
    "multinli": download_multinli,
    "xcopa": download_xcopa,
    "tydiqa": download_tydiqa,
    "flores": download_flores,
    "massive": download_massive,
}


def _update_checksums(output_dir: Path) -> None:
    """Recompute and save MD5 checksums for all downloaded JSONL files."""
    checksums: dict[str, str] = {}
    for jsonl_path in sorted(output_dir.rglob("*.jsonl")):
        rel = str(jsonl_path.relative_to(output_dir))
        checksums[rel] = _md5(jsonl_path)
    CHECKSUM_FILE.parent.mkdir(parents=True, exist_ok=True)
    with CHECKSUM_FILE.open("w") as fh:
        json.dump(checksums, fh, indent=2)
    logger.info("Checksums updated → %s (%d files)", CHECKSUM_FILE, len(checksums))


def main() -> None:
    """CLI entry point for the data download script."""
    parser = argparse.ArgumentParser(
        description="Download all TRAIL evaluation datasets."
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download all registered datasets.",
    )
    parser.add_argument(
        "--dataset",
        nargs="+",
        choices=list(DOWNLOAD_FN_REGISTRY.keys()),
        default=None,
        help="Specific dataset(s) to download.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for raw data. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--skip-checksums",
        action="store_true",
        help="Skip checksum update after download.",
    )

    args = parser.parse_args()

    if not args.all and args.dataset is None:
        parser.error("Specify --all or --dataset <name>.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets_to_download = (
        list(DOWNLOAD_FN_REGISTRY.keys()) if args.all else args.dataset
    )

    logger.info("Downloading %d dataset(s) → %s", len(datasets_to_download), output_dir)
    logger.info("─" * 60)

    failed: list[str] = []
    for name in datasets_to_download:
        fn = DOWNLOAD_FN_REGISTRY[name]
        desc = DATASET_REGISTRY.get(name, {}).get("description", name)
        logger.info("[%s] %s", name.upper(), desc)
        try:
            fn(output_dir)
        except Exception as exc:
            logger.error("  FAILED: %s", exc)
            failed.append(name)
        logger.info("─" * 60)

    if not args.skip_checksums:
        _update_checksums(output_dir)

    # Summary
    n_ok = len(datasets_to_download) - len(failed)
    logger.info("Download summary: %d/%d succeeded.", n_ok, len(datasets_to_download))
    if failed:
        logger.warning("Failed: %s", ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
