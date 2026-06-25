# TransNetV2 Scene Detection Pipeline


## Requirements

- Python 3.12 recommended
- FFmpeg and ffprobe installed and available in PATH
- TransNetV2 model weights
- Python dependencies from `requirements.txt`

Check FFmpeg:

```bash
ffmpeg -version
ffprobe -version
```

## Setup
Create and activate a virtual environment
MacOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows:
```bash
python3 -m venv .venv
.venv\Scripts\activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

Clone TransNetV2 if it is not already available:
```bash
git clone https://github.com/YangTuanAnh/transnetv2_pytorch
```

The script expects the model weights here:
```text
/"YOUR_ROOT_FOLDER"/AIC/Main/transnetv2-pytorch/transnetv2-pytorch/transnetv2-pytorch-weights.pth
```

## Dataset Layout
Expected folder structure:
```text
/"YOUR_ROOT_FOLDER"/AIC/
├── Videos/
│   └── group_id
│       └── video_id.mp4
├── csv/
│   └── video_id.csv
└── Main/
    ├── transnetv2_pytorch
    ├── cut_frame_ffmpeg.py
    ├── cut_scene_pytorch_gpu.py
    ├── requirements.txt
    ├── .gitignore
    └── README.md
```

## Run
```bash
python cut_scene_pytorch_gpu.py
python cut_frame_ffmpeg.py
```

## Outputs
The scripts write these files under `DATASET_ROOT`:
```text
scene_segments_pytorch
├── video_id.json
checkpoint_frames_gpu_batch.json
checkpoint_transnetv2_pytorch.json
```

Example `scene_segments_pytorch/video_id.json`:

```json
[
  {
    "start_frame": 0,
    "end_frame": 124
  },
  {
    "start_frame": 125,
    "end_frame": 300
  }
]
```

## Resume Behavior
The pipeline saves progress after each completed video. If the script stops, run it again and it will skip videos already listed in `checkpoint_transnetv2.json`.

To force a full rerun, delete:
```text
checkpoint_transnetv2_pytorch.json
checkpoint_frames_gpu_batch.json
```
