# VideoClipper

## Introduction
This recipe provides a method for automatically segmenting long videos and transcribing them into subtitle files. It uses the FunASR series of models for speech activity detection, speech recognition, and punctuation prediction in the video, and then trims long audio files based on terminating punctuation marks. We use a CIF-based model to timestamp long Chinese text for trimming, achieving an accuracy of over 95%. However, due to the difficulty of timestamp prediction for English, the prediction accuracy of the FunASR-based CIF model is relatively low. Therefore, we use Qwen3-ASR to achieve automatic ASR and sentence-by-sentence segmentation for English videos.

This recipe currently supports long videos in both Chinese and English. For batch video content, we have implemented concurrency optimizations and now support high-concurrency CPU and multi-GPU operation.

## Usage
### Quick Start
For high-concurrency batch processing of videos, please place all videos in the input directory according to Illustrate's requirements.

Chinese:
```
bash run.sh --stage 1 --stop_stage 2 --input datasets/raw_zh --output datasets/clean/zh --lang zh --device cpu
```

English:
```
bash run.sh --stage 1 --stop_stage 2 --input datasets/raw_en --output datasets/clean/en --lang en --device gpu
```

We also provide a FunASR-based English model; if you'd like to try it, you can change the code executed in run.sh to videoclipper_en_funasr.py.

If you want to test a single video sample, you can execute:

Chinese:
```
bash run.sh -stage 1 --stop_stage 2 --input datasets/raw_zh/红楼梦/01.mp4 --output datasets/clean/zh --lang zh --device cpu
```

English:
```
bash run.sh -stage 1 --stop_stage 2 --input datasets/raw_en/小谢尔顿第一季/01.mp4 --output datasets/clean/en --lang en --device gpu
```

### Group short sentences in Stage 2

The default is still one clip per ASR sentence. To keep nearby turns in one
clip, reuse an existing Stage 1 directory (`--output`) and pass a YAML file.
Save the following as `dialogue.yaml`:

```yaml
output_dir: datasets/dialogues/zh
mode: dialogue
max_gap_ms: 800
max_duration_ms: 30000
min_duration_ms: 1000
min_sentences: 2
min_speakers: 2
```

```bash
bash run.sh --stage 2 --stop_stage 2 --input datasets/raw_zh \
    --output datasets/clean/zh --segment_config dialogue.yaml
```

- `dialogue` accepts speaker changes. Use `mode: speaker` and `min_speakers: 1`
  to join only consecutive sentences with the same known speaker. Unknown
  speakers do not count toward the minimum. Use `min_speakers: 0` for input
  without speaker labels.
- Groups grow in time order up to the gap and duration limits, including
  pauses and overlapping turns. Each sentence belongs to at most one group.
  A sentence longer than the maximum is skipped, as are finished groups below
  any minimum. The original ASR state is unchanged.
- Use a fresh `output_dir` for each configuration, separate from the Stage 1
  directory. Use this new directory as `--root` for speaker diarization.
  Each clip has its own subtitle timeline and retains individual speaker
  labels. A rerun checks the files for each group, including separated audio
  tracks when present.

## Illustrate
  
- For English videos, please execute the following commands in this directory to configure the Qwen3-ASR environment and pre-download the model files to your local machine.
```
pip install -U qwen-asr[vllm]
pip install -U flash-attn --no-build-isolation
modelscope download --model Qwen/Qwen3-ASR-1.7B --local_dir ./Qwen3-ASR-1.7B
modelscope download --model Qwen/Qwen3-ForcedAligner-0.6B --local_dir ./Qwen3-ForcedAligner-0.6B
```

- We recommend performing the Speech Separation stage first to obtain a clean vocal track. The code will automatically detect whether a vocals folder exists in the same directory as each mp4 video, which can significantly reduce the CER and WER of the ASR model.

- The input directory structure is as follows:
```
datasets/raw_zh/
│
└───film name 1
│   │   01.mp4
│   │   01.wav
│   │   02.mp4
│   │   02.wav
│   │   ...
│   └───vocals
│   │       │   01.wav
│   │       │   02.wav
│   │       │   ...
│   │
│   └───instrumental
│   │       │   01.wav
│   │       │   02.wav
│   │       │   ...
│   
└───film name 2
│   ...
```
- The output directory structure is as follows:
```
datasets/clean/zh
│
└───film name 1
│   │
│   └───01
│   │   │   total.srt
│   │   │   sentences
│   │   │   timestamp
│   │   │   recog_res_raw
│   │   └───clipped
│   │   │   │   01_00_00_00_00.mp4
│   │   │   │   01_00_00_00_00.srt
│   │   │   │   01_00_00_00_00.wav
│   │   │   ...
│   │   │ 
│   │   └───vocals
│   │       │   01_00_00_00_00.wav
│   │       │   01_00_00_08_69.wav
│   │       ...
│   └───02
│   │   │   total.srt
│   │   │   sentences
│   │   │   timestamp
│   │   │   recog_res_raw
│   │   └───clipped
│   │   │   │   02_00_00_00_00.mp4
│   │   │   │   02_00_00_00_00.srt
│   │   │   │   02_00_00_00_00.wav
│   │   │   ...
│   │   │ 
│   │   └───vocals
│   │       │   02_00_00_00_00.wav
│   │       │   02_00_00_08_69.wav
│   │       ...
│   ...
│   
└───film name 2
│   ...
```
