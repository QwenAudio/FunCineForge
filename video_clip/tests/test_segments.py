"""Offline tests for Stage 2 sentence grouping."""
import unittest
from copy import deepcopy

from video_clip.utils.segments import SegmentConfig, build_segments
from video_clip.utils.subtitle_utils import generate_srt_clip


def sentence(start, end, speaker):
    return {"start": start, "end": end, "spk": speaker, "text": "你好",
            "timestamp": [[start, end]]}


def group(sentences, **options):
    return list(build_segments(sentences, SegmentConfig("clips", **options)))


class SegmentTest(unittest.TestCase):
    def test_dialogue_keeps_cues_and_speakers_in_local_time(self):
        sentences = [sentence(1000, 1500, 0), sentence(1600, 2200, 1),
                     sentence(4000, 4100, 0)]
        original = deepcopy(sentences)
        result = group(sentences, min_speakers=2, min_sentences=2, max_gap_ms=100)
        self.assertEqual(result, [sentences[:2]])
        srt, _, _ = generate_srt_clip(result[0], 1, 2.2)
        self.assertIn("1  spk0\n00:00:00,000 --> 00:00:00,500", srt)
        self.assertIn("2  spk1\n00:00:00,600 --> 00:00:01,200", srt)
        self.assertEqual(sentences, original)

    def test_speaker_changes_and_unknown_ids_are_boundaries(self):
        sentences = [sentence(i * 100, (i + 1) * 100, speaker)
                     for i, speaker in enumerate([0, 0, 1, None, None, 1])]
        result = group(sentences, mode="speaker")
        self.assertEqual([len(clip) for clip in result], [2, 1, 1, 1, 1])
        self.assertEqual(group(sentences[2:], min_speakers=2), [])

    def test_limits_use_furthest_end_and_include_exact_boundaries(self):
        sentences = [sentence(0, 800, 1), sentence(20, 90, 0),
                     sentence(900, 1000, 1), sentence(1050, 1800, 1)]
        result = group(sentences, max_gap_ms=100, max_duration_ms=1000)
        self.assertEqual(result, [sentences[:3], sentences[3:]])
        self.assertEqual(group(sentences, max_gap_ms=100, max_duration_ms=1000,
                               min_duration_ms=800), [sentences[:3]])

    def test_filters_and_invalid_configuration(self):
        self.assertEqual(group([]), [])
        self.assertEqual(group([sentence(0, 1100, 1)], max_duration_ms=1000), [])
        for options in ({"min_speakers": 2, "mode": "speaker"},
                        {"min_duration_ms": 30, "max_duration_ms": 20},
                        {"max_gap_ms": -1}, {"min_sentences": 0}):
            with self.assertRaises(ValueError):
                group([], **options)
        with self.assertRaises(ValueError):
            group([sentence(50, 200, 0), sentence(10, 80, 1)])
