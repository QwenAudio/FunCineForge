import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import build_datasets as builder


def accepted(path, lang, tokenizer):
    film, _ = path.split("/")
    return {
        "film": film, "status": "success", "sample_type": "dialogue",
        "rttm_is_subset": False, "cot_is_subset": False, "is_equal": True,
        "record": {"utt": path, "source": lang},
    }


class DatasetSplitTest(unittest.TestCase):
    def build(self, paths, workers=1, **options):
        with TemporaryDirectory() as directory, \
                patch.object(builder.AutoTokenizer, "from_pretrained"), \
                patch.object(builder, "find_rttm_files", return_value=paths), \
                patch.object(builder, "process_single_rttm", accepted), \
                patch.object(builder, "compute_and_save_film_stats"):
            builder.batch_process(None, directory, directory, "local", workers, True, **options)
            return tuple(
                [json.loads(line)["utt"] for line in (Path(directory) / name).read_text(encoding="utf-8").splitlines()]
                for name in ("train.jsonl", "test.jsonl")
            )

    def test_repeatable_across_discovery_order_and_worker_count(self):
        paths = [f"{film}/{i}" for film in ("Film B", "Film A") for i in range(12)]
        train, test = self.build(paths)
        self.assertEqual(self.build(paths[::-1], workers=4), (train, test))
        self.assertEqual(len(test), 10)
        self.assertNotEqual(self.build(paths, seed=42)[1], test)
        self.assertCountEqual(train + test, paths)
        self.assertFalse(set(train) & set(test))

    def test_short_film_does_not_interrupt_other_films(self):
        short = ["Short/1", "Short/2"]
        paths = short + [f"Long/{i}" for i in range(9)]
        train, test = self.build(paths)
        self.assertTrue(set(short) <= set(test))
        self.assertEqual(len(test), 7)
        self.assertCountEqual(train + test, paths)

    def test_negative_holdout_is_rejected_before_loading(self):
        with self.assertRaisesRegex(ValueError, "test_per_film"):
            builder.batch_process(None, None, ".", "unused", 1, True, test_per_film=-1)

    def test_custom_holdout_and_train_only(self):
        paths = [f"Film/{i}" for i in range(4)]
        train, test = self.build(paths, test_per_film=1)
        self.assertEqual((len(train), len(test)), (3, 1))
        self.assertEqual(self.build(paths, test_per_film=0), (paths, []))
