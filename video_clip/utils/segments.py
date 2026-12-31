"""Optional Stage 2 grouping of timestamped ASR sentences (milliseconds)."""
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class SegmentConfig:
    output_dir: str
    mode: str = "dialogue"
    max_gap_ms: int = 800
    max_duration_ms: int = 30000
    min_duration_ms: int = 0
    min_sentences: int = 1
    min_speakers: int = 0

    def __post_init__(self):
        if not isinstance(self.output_dir, str) or not self.output_dir.strip():
            raise ValueError("Set output_dir to a separate directory for grouped clips")
        if self.mode not in ("speaker", "dialogue"):
            raise ValueError("mode must be speaker or dialogue")
        for key in ("max_gap_ms", "max_duration_ms", "min_duration_ms", "min_sentences", "min_speakers"):
            value = getattr(self, key)
            if type(value) is not int or value < 0:
                raise ValueError(f"{key} must be a non-negative integer")
        if not self.max_duration_ms or self.min_duration_ms > self.max_duration_ms:
            raise ValueError("Invalid segment duration limits")
        if not self.min_sentences or (self.mode == "speaker" and self.min_speakers > 1):
            raise ValueError("Invalid sentence or speaker minimum for this mode")


def load_segment_config(path, asr_dir):
    with open(path, encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    if not isinstance(settings, dict) or "output_dir" not in settings:
        raise ValueError("Expected a segment configuration with an output_dir")
    config = SegmentConfig(**settings)
    if Path(config.output_dir).resolve() == Path(asr_dir).resolve():
        raise ValueError("Use a different output_dir for grouped clips and ASR results")
    return config


def speaker_id(sentence):
    speaker = sentence.get("spk")
    return None if speaker in (None, "", "unknown", -1) else speaker


def build_segments(sentences, config):
    """Group consecutive sentences without splitting a sentence or losing its speaker."""
    group = []
    end = 0
    speakers = set()

    def qualifies():
        return (len(group) >= config.min_sentences
                and end - group[0]["start"] >= config.min_duration_ms
                and len(speakers) >= config.min_speakers)

    previous_start = -1
    for sentence in sentences:
        start, stop = sentence["start"], sentence["end"]
        if start < 0 or start < previous_start or stop <= start:
            raise ValueError("Expected chronological ASR sentences with positive duration")
        previous_start = start
        speaker = speaker_id(sentence)
        if group and (
            start - end > config.max_gap_ms
            or max(stop, end) - group[0]["start"] > config.max_duration_ms
            or (config.mode == "speaker" and (speaker is None or speaker not in speakers))
        ):
            if qualifies():
                yield group
            group = []
            speakers = set()

        if stop - start > config.max_duration_ms:
            continue
        end = max(end, stop) if group else stop
        group.append(sentence)
        if speaker is not None:
            speakers.add(speaker)

    if qualifies():
        yield group
