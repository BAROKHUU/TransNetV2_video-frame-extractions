"""
TransNetV2 scene detection pipeline rewritten for PyTorch GPU inference.

This script preserves the logic of the original TensorFlow pipeline:
- scan videos and matching CSV files by stem
- read FPS from CSV
- decode each video with FFmpeg directly to RGB 48x27 frames
- run TransNetV2 scene-boundary inference
- convert frame predictions to scene segments
- save one JSON per video
- maintain checkpoint and error JSON files

Important:
- This is inference-only.
- You need PyTorch weights, for example: transnetv2-pytorch-weights.pth
- If you only have the TensorFlow SavedModel folder, convert it first using the official
  inference-pytorch/convert_weights.py script from TransNetV2.
"""

import os
import json
import random
import traceback
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


# ============================================================
# USER CONFIG
# ============================================================

DATASET_ROOT = r"/home/baokhuu/AIC"

VIDEOS_ROOT = Path(DATASET_ROOT) / "Videos"
CSV_ROOT = Path(DATASET_ROOT) / "csv"

# PyTorch checkpoint path, NOT TensorFlow SavedModel directory.
# Example expected file: /home/baokhuu/AIC/TransNetV2/inference-pytorch/transnetv2-pytorch-weights.pth
PYTORCH_WEIGHTS_PATH = Path(DATASET_ROOT) / "Main" / "transnetv2_pytorch" / "transnetv2_pytorch" / "transnetv2-pytorch-weights.pth"

OUTPUT_JSON_DIR = Path(DATASET_ROOT) / "scene_segments_pytorch"
CHECKPOINT_JSON = Path(DATASET_ROOT) / "checkpoint_transnetv2_pytorch.json"
ERROR_JSON = Path(DATASET_ROOT) / "errors_transnetv2_pytorch.json"


# ============================================================
# TRANSNETV2 CONFIG
# ============================================================

TRANSNET_WIDTH = 48
TRANSNET_HEIGHT = 27
THRESHOLD = 0.3
MIN_SCENE_LENGTH = 1

# GPU config
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = False  # keep False for closest numerical behavior to original inference


# ============================================================
# TRANSNETV2 PYTORCH MODEL
# Based on official inference-pytorch architecture.
# ============================================================

class TransNetV2Torch(nn.Module):
    def __init__(
        self,
        F_base=16,
        L=3,
        S=2,
        D=1024,
        use_many_hot_targets=True,
        use_frame_similarity=True,
        use_color_histograms=True,
        use_mean_pooling=False,
        dropout_rate=0.5,
    ):
        super().__init__()

        self.SDDCNN = nn.ModuleList(
            [StackedDDCNNV2(in_filters=3, n_blocks=S, filters=F_base, stochastic_depth_drop_prob=0.0)]
            + [
                StackedDDCNNV2(
                    in_filters=(F_base * 2 ** (i - 1)) * 4,
                    n_blocks=S,
                    filters=F_base * 2 ** i,
                )
                for i in range(1, L)
            ]
        )

        self.frame_sim_layer = (
            FrameSimilarity(
                sum([(F_base * 2 ** i) * 4 for i in range(L)]),
                lookup_window=101,
                output_dim=128,
                similarity_dim=128,
                use_bias=True,
            )
            if use_frame_similarity
            else None
        )

        self.color_hist_layer = (
            ColorHistograms(lookup_window=101, output_dim=128)
            if use_color_histograms
            else None
        )

        self.dropout = nn.Dropout(dropout_rate) if dropout_rate is not None else None

        output_dim = ((F_base * 2 ** (L - 1)) * 4) * 3 * 6
        if use_frame_similarity:
            output_dim += 128
        if use_color_histograms:
            output_dim += 128

        self.fc1 = nn.Linear(output_dim, D)
        self.cls_layer1 = nn.Linear(D, 1)
        self.cls_layer2 = nn.Linear(D, 1) if use_many_hot_targets else None
        self.use_mean_pooling = use_mean_pooling

    def forward(self, inputs):
        if not (isinstance(inputs, torch.Tensor) and list(inputs.shape[2:]) == [27, 48, 3]):
            raise ValueError("Input must have shape [batch, frames, 27, 48, 3].")
        if inputs.dtype != torch.uint8:
            raise ValueError("Input tensor must be torch.uint8, RGB, range 0..255.")

        # [B, T, H, W, C] uint8 -> [B, C, T, H, W] float32 in 0..1
        x = inputs.permute(0, 4, 1, 2, 3).float().div_(255.0)

        block_features = []
        for block in self.SDDCNN:
            x = block(x)
            block_features.append(x)

        if self.use_mean_pooling:
            x = torch.mean(x, dim=[3, 4])
            x = x.permute(0, 2, 1)
        else:
            x = x.permute(0, 2, 3, 4, 1)
            x = x.reshape(x.shape[0], x.shape[1], -1)

        if self.frame_sim_layer is not None:
            x = torch.cat([self.frame_sim_layer(block_features), x], dim=2)

        if self.color_hist_layer is not None:
            x = torch.cat([self.color_hist_layer(inputs), x], dim=2)

        x = F.relu(self.fc1(x))
        if self.dropout is not None:
            x = self.dropout(x)

        one_hot = self.cls_layer1(x)
        if self.cls_layer2 is not None:
            return one_hot, {"many_hot": self.cls_layer2(x)}
        return one_hot


class StackedDDCNNV2(nn.Module):
    def __init__(self, in_filters, n_blocks, filters, shortcut=True, pool_type="avg", stochastic_depth_drop_prob=0.0):
        super().__init__()
        if pool_type not in {"max", "avg"}:
            raise ValueError("pool_type must be 'max' or 'avg'.")

        self.shortcut = shortcut
        self.DDCNN = nn.ModuleList(
            [
                DilatedDCNNV2(
                    in_filters if i == 1 else filters * 4,
                    filters,
                    activation=F.relu if i != n_blocks else None,
                )
                for i in range(1, n_blocks + 1)
            ]
        )
        self.pool = nn.MaxPool3d(kernel_size=(1, 2, 2)) if pool_type == "max" else nn.AvgPool3d(kernel_size=(1, 2, 2))
        self.stochastic_depth_drop_prob = stochastic_depth_drop_prob

    def forward(self, inputs):
        x = inputs
        shortcut = None

        for block in self.DDCNN:
            x = block(x)
            if shortcut is None:
                shortcut = x
            x = F.relu(x)

        if self.shortcut is not None:
            if self.stochastic_depth_drop_prob != 0.0:
                if self.training:
                    if random.random() < self.stochastic_depth_drop_prob:
                        x = shortcut
                    else:
                        x = x + shortcut
                else:
                    x = (1 - self.stochastic_depth_drop_prob) * x + shortcut
            else:
                x = x + shortcut

        return self.pool(x)


class DilatedDCNNV2(nn.Module):
    def __init__(self, in_filters, filters, batch_norm=True, activation=None):
        super().__init__()
        self.Conv3D_1 = Conv3DConfigurable(in_filters, filters, dilation_rate=1, use_bias=not batch_norm)
        self.Conv3D_2 = Conv3DConfigurable(in_filters, filters, dilation_rate=2, use_bias=not batch_norm)
        self.Conv3D_4 = Conv3DConfigurable(in_filters, filters, dilation_rate=4, use_bias=not batch_norm)
        self.Conv3D_8 = Conv3DConfigurable(in_filters, filters, dilation_rate=8, use_bias=not batch_norm)
        self.bn = nn.BatchNorm3d(filters * 4, eps=1e-3) if batch_norm else None
        self.activation = activation

    def forward(self, inputs):
        conv1 = self.Conv3D_1(inputs)
        conv2 = self.Conv3D_2(inputs)
        conv3 = self.Conv3D_4(inputs)
        conv4 = self.Conv3D_8(inputs)
        x = torch.cat([conv1, conv2, conv3, conv4], dim=1)
        if self.bn is not None:
            x = self.bn(x)
        if self.activation is not None:
            x = self.activation(x)
        return x


class Conv3DConfigurable(nn.Module):
    def __init__(self, in_filters, filters, dilation_rate, separable=True, use_bias=True):
        super().__init__()
        if separable:
            conv1 = nn.Conv3d(
                in_filters,
                2 * filters,
                kernel_size=(1, 3, 3),
                dilation=(1, 1, 1),
                padding=(0, 1, 1),
                bias=False,
            )
            conv2 = nn.Conv3d(
                2 * filters,
                filters,
                kernel_size=(3, 1, 1),
                dilation=(dilation_rate, 1, 1),
                padding=(dilation_rate, 0, 0),
                bias=use_bias,
            )
            self.layers = nn.ModuleList([conv1, conv2])
        else:
            conv = nn.Conv3d(
                in_filters,
                filters,
                kernel_size=3,
                dilation=(dilation_rate, 1, 1),
                padding=(dilation_rate, 1, 1),
                bias=use_bias,
            )
            self.layers = nn.ModuleList([conv])

    def forward(self, inputs):
        x = inputs
        for layer in self.layers:
            x = layer(x)
        return x


class FrameSimilarity(nn.Module):
    def __init__(self, in_filters, similarity_dim=128, lookup_window=101, output_dim=128, use_bias=False):
        super().__init__()
        if lookup_window % 2 != 1:
            raise ValueError("lookup_window must be an odd integer.")
        self.projection = nn.Linear(in_filters, similarity_dim, bias=use_bias)
        self.fc = nn.Linear(lookup_window, output_dim)
        self.lookup_window = lookup_window

    def forward(self, inputs):
        x = torch.cat([torch.mean(item, dim=[3, 4]) for item in inputs], dim=1)
        x = torch.transpose(x, 1, 2)
        x = self.projection(x)
        x = F.normalize(x, p=2, dim=2)

        batch_size, time_window = x.shape[0], x.shape[1]
        similarities = torch.bmm(x, x.transpose(1, 2))
        similarities_padded = F.pad(similarities, [(self.lookup_window - 1) // 2, (self.lookup_window - 1) // 2])

        batch_indices = torch.arange(0, batch_size, device=x.device).view(batch_size, 1, 1).repeat(1, time_window, self.lookup_window)
        time_indices = torch.arange(0, time_window, device=x.device).view(1, time_window, 1).repeat(batch_size, 1, self.lookup_window)
        lookup_indices = (
            torch.arange(0, self.lookup_window, device=x.device).view(1, 1, self.lookup_window).repeat(batch_size, time_window, 1)
            + time_indices
        )

        similarities = similarities_padded[batch_indices, time_indices, lookup_indices]
        return F.relu(self.fc(similarities))


class ColorHistograms(nn.Module):
    def __init__(self, lookup_window=101, output_dim=None):
        super().__init__()
        if lookup_window % 2 != 1:
            raise ValueError("lookup_window must be an odd integer.")
        self.fc = nn.Linear(lookup_window, output_dim) if output_dim is not None else None
        self.lookup_window = lookup_window

    @staticmethod
    def compute_color_histograms(frames):
        frames = frames.int()

        def get_bin(frames_inner):
            r, g, b = frames_inner[:, :, 0], frames_inner[:, :, 1], frames_inner[:, :, 2]
            r, g, b = r >> 5, g >> 5, b >> 5
            return (r << 6) + (g << 3) + b

        batch_size, time_window, height, width, no_channels = frames.shape
        if no_channels != 3:
            raise ValueError("Expected 3 RGB channels.")

        frames_flatten = frames.view(batch_size * time_window, height * width, 3)
        binned_values = get_bin(frames_flatten)
        frame_bin_prefix = (torch.arange(0, batch_size * time_window, device=frames.device) << 9).view(-1, 1)
        binned_values = (binned_values + frame_bin_prefix).view(-1)

        histograms = torch.zeros(batch_size * time_window * 512, dtype=torch.int32, device=frames.device)
        histograms.scatter_add_(0, binned_values, torch.ones(len(binned_values), dtype=torch.int32, device=frames.device))
        histograms = histograms.view(batch_size, time_window, 512).float()
        return F.normalize(histograms, p=2, dim=2)

    def forward(self, inputs):
        x = self.compute_color_histograms(inputs)
        batch_size, time_window = x.shape[0], x.shape[1]

        similarities = torch.bmm(x, x.transpose(1, 2))
        similarities_padded = F.pad(similarities, [(self.lookup_window - 1) // 2, (self.lookup_window - 1) // 2])

        batch_indices = torch.arange(0, batch_size, device=x.device).view(batch_size, 1, 1).repeat(1, time_window, self.lookup_window)
        time_indices = torch.arange(0, time_window, device=x.device).view(1, time_window, 1).repeat(batch_size, 1, self.lookup_window)
        lookup_indices = (
            torch.arange(0, self.lookup_window, device=x.device).view(1, 1, self.lookup_window).repeat(batch_size, time_window, 1)
            + time_indices
        )

        similarities = similarities_padded[batch_indices, time_indices, lookup_indices]
        if self.fc is not None:
            return F.relu(self.fc(similarities))
        return similarities


# ============================================================
# JSON UTILS
# ============================================================

def load_json(path, default):
    path = Path(path)
    if not path.exists():
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        print(f"[WARNING] Could not read JSON file: {path}")
        return default


def save_json_atomic(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    os.replace(temp_path, path)


# ============================================================
# SCAN FILES
# ============================================================

def scan_videos(videos_root):
    videos_root = Path(videos_root)
    allowed_exts = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v"}
    video_map = {}
    for path in videos_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in allowed_exts:
            video_map[path.stem] = str(path)
    return video_map


def scan_csv_files(csv_root):
    csv_root = Path(csv_root)
    csv_map = {}
    for path in csv_root.rglob("*.csv"):
        if path.is_file():
            csv_map[path.stem] = str(path)
    return csv_map


# ============================================================
# CSV FPS
# ============================================================

def read_fps_from_video_csv(csv_path):
    df = pd.read_csv(csv_path)
    lower_map = {str(col).lower(): col for col in df.columns}

    if "fps" not in lower_map:
        raise ValueError(f"Cannot find 'fps' column in CSV: {csv_path}")

    fps_col = lower_map["fps"]
    fps_values = df[fps_col].dropna().unique()

    if len(fps_values) == 0:
        raise ValueError(f"No FPS value found in CSV: {csv_path}")

    fps = float(fps_values[0])
    if fps <= 0:
        raise ValueError(f"Invalid FPS value in {csv_path}: {fps}")

    return fps


# ============================================================
# VIDEO LOADING
# ============================================================

def load_video_frames_for_transnet(video_path):
    """
    Decode video with FFmpeg and resize directly to RGB 48x27.

    Output shape:
        [num_frames, 27, 48, 3]
    dtype:
        np.uint8
    """
    video_path = str(video_path)
    frame_size = TRANSNET_WIDTH * TRANSNET_HEIGHT * 3

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-i", video_path,
        "-vf", f"scale={TRANSNET_WIDTH}:{TRANSNET_HEIGHT}:flags=fast_bilinear",
        "-pix_fmt", "rgb24",
        "-f", "rawvideo",
        "pipe:1",
    ]

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=10**8,
    )

    frames = []
    while True:
        raw = process.stdout.read(frame_size)
        if len(raw) == 0:
            break
        if len(raw) != frame_size:
            print(f"[WARNING] Incomplete frame from video: {video_path}")
            break
        frame = np.frombuffer(raw, dtype=np.uint8).reshape((TRANSNET_HEIGHT, TRANSNET_WIDTH, 3))
        frames.append(frame)

    stderr = process.stderr.read().decode("utf-8", errors="ignore")
    process.stdout.close()
    process.stderr.close()
    process.wait()

    if len(frames) == 0:
        raise RuntimeError(
            f"No frames decoded by FFmpeg from video: {video_path}\n"
            f"FFmpeg error:\n{stderr}"
        )

    return np.stack(frames, axis=0).astype(np.uint8)


def get_total_frames_ffprobe(video_path):
    video_path = str(video_path)

    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-count_frames",
        "-show_entries", "stream=nb_read_frames",
        "-of", "default=nokey=1:noprint_wrappers=1",
        video_path,
    ]

    try:
        output = subprocess.check_output(cmd).decode("utf-8").strip()
        if output and output != "N/A":
            return int(output)
    except Exception:
        pass

    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=nb_frames",
        "-of", "default=nokey=1:noprint_wrappers=1",
        video_path,
    ]

    output = subprocess.check_output(cmd).decode("utf-8").strip()
    if not output or output == "N/A":
        raise RuntimeError(f"Cannot get total frames from video: {video_path}")
    return int(output)


# ============================================================
# SCENE POSTPROCESSING
# ============================================================

def remove_short_segments(segments, min_scene_len=1):
    if min_scene_len <= 1:
        return segments
    if not segments:
        return []

    cleaned = []
    for seg in segments:
        length = seg["end_frame"] - seg["start_frame"] + 1
        if length < min_scene_len and cleaned:
            cleaned[-1]["end_frame"] = seg["end_frame"]
        else:
            cleaned.append(seg)
    return cleaned


def predictions_to_scenes(predictions, threshold=0.5):
    """Same logic as official TransNetV2 predictions_to_scenes."""
    predictions = (predictions > threshold).astype(np.uint8)
    scenes = []
    t_prev, start = 0, 0

    for i, t in enumerate(predictions):
        if t_prev == 1 and t == 0:
            start = i
        if t_prev == 0 and t == 1 and i != 0:
            scenes.append([start, i])
        t_prev = int(t)

    if len(predictions) > 0 and t == 0:
        scenes.append([start, i])

    if len(scenes) == 0:
        return np.array([[0, len(predictions) - 1]], dtype=np.int32)

    return np.array(scenes, dtype=np.int32)


def input_windows_100_stride_50(frames):
    """
    Official TransNetV2 windowing logic:
    - pad 25 frames at the start
    - pad end so windows of 100 with stride 50 fully cover the video
    - use center 50 predictions [25:75] from each window
    """
    if len(frames) == 0:
        raise ValueError("Cannot predict empty frame array.")

    no_padded_frames_start = 25
    no_padded_frames_end = 25 + 50 - (len(frames) % 50 if len(frames) % 50 != 0 else 50)

    start_frame = np.expand_dims(frames[0], axis=0)
    end_frame = np.expand_dims(frames[-1], axis=0)

    padded_inputs = np.concatenate(
        [start_frame] * no_padded_frames_start + [frames] + [end_frame] * no_padded_frames_end,
        axis=0,
    )

    ptr = 0
    while ptr + 100 <= len(padded_inputs):
        yield padded_inputs[ptr:ptr + 100]
        ptr += 50


def transnet_predict_scenes_torch(model, frames, threshold, device):
    model.eval()
    single_predictions = []
    many_predictions = []

    total_windows = int(np.ceil(len(frames) / 50.0))

    with torch.inference_mode():
        for window_index, window in enumerate(input_windows_100_stride_50(frames), start=1):
            inp = torch.from_numpy(window[np.newaxis]).to(device=device, dtype=torch.uint8, non_blocking=True)

            if USE_AMP and device.startswith("cuda"):
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    single_logits, all_logits = model(inp)
            else:
                single_logits, all_logits = model(inp)

            single_frame_pred = torch.sigmoid(single_logits)[0, 25:75, 0].detach().cpu().numpy()
            all_frame_pred = torch.sigmoid(all_logits["many_hot"])[0, 25:75, 0].detach().cpu().numpy()

            single_predictions.append(single_frame_pred)
            many_predictions.append(all_frame_pred)

            print(
                "\r[TransNetV2-PyTorch] Processing video frames {}/{} | window {}/{}".format(
                    min(window_index * 50, len(frames)), len(frames), window_index, total_windows
                ),
                end="",
            )

    print("")

    single_frame_predictions = np.concatenate(single_predictions, axis=0)[:len(frames)]
    many_frame_predictions = np.concatenate(many_predictions, axis=0)[:len(frames)]

    print(f"Prediction shape: {single_frame_predictions.shape}")
    print(f"Max score:        {float(np.max(single_frame_predictions)):.6f}")
    print(f"Mean score:       {float(np.mean(single_frame_predictions)):.6f}")

    scenes = predictions_to_scenes(single_frame_predictions, threshold=threshold)

    segments = [
        {"start_frame": int(start_frame), "end_frame": int(end_frame)}
        for start_frame, end_frame in scenes
    ]

    return segments, single_frame_predictions, many_frame_predictions


# ============================================================
# MODEL LOADING
# ============================================================

def load_transnetv2_torch(weights_path, device):
    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(
            f"PyTorch weights file does not exist: {weights_path}\n"
            "You need transnetv2-pytorch-weights.pth. If you only have TensorFlow weights, "
            "convert them first with the official inference-pytorch/convert_weights.py script."
        )

    print(f"Loading PyTorch TransNetV2 weights: {weights_path}")
    print(f"Device: {device}")

    model = TransNetV2Torch()
    state_dict = torch.load(str(weights_path), map_location=device, weights_only=True)

    # Some checkpoints are saved as {'state_dict': ...}; official file is usually a raw state_dict.
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    print("Model device:", next(model.parameters()).device)
    model.eval()
    return model


# ============================================================
# ERROR LOGGING
# ============================================================

def save_error(error_log_path, video_id, video_path, csv_path, error):
    error_data = load_json(error_log_path, default={})
    error_data[video_id] = {
        "video_path": str(video_path),
        "csv_path": str(csv_path),
        "error": str(error),
        "traceback": traceback.format_exc(),
    }
    save_json_atomic(error_data, error_log_path)


# ============================================================
# MAIN
# ============================================================

def run_pipeline():
    print("========== TransNetV2 PyTorch GPU Scene Detection Pipeline ==========")
    print(f"DATASET_ROOT:          {DATASET_ROOT}")
    print(f"VIDEOS_ROOT:           {VIDEOS_ROOT}")
    print(f"CSV_ROOT:              {CSV_ROOT}")
    print(f"PYTORCH_WEIGHTS_PATH:  {PYTORCH_WEIGHTS_PATH}")
    print(f"OUTPUT_JSON_DIR:       {OUTPUT_JSON_DIR}")
    print(f"DEVICE:                {DEVICE}")

    if DEVICE == "cpu":
        print("[WARNING] CUDA is not available. The script will run on CPU.")

    if not Path(VIDEOS_ROOT).exists():
        raise FileNotFoundError(f"VIDEOS_ROOT does not exist: {VIDEOS_ROOT}")
    if not Path(CSV_ROOT).exists():
        raise FileNotFoundError(f"CSV_ROOT does not exist: {CSV_ROOT}")
    if not Path(PYTORCH_WEIGHTS_PATH).exists():
        raise FileNotFoundError(f"PYTORCH_WEIGHTS_PATH does not exist: {PYTORCH_WEIGHTS_PATH}")

    OUTPUT_JSON_DIR.mkdir(parents=True, exist_ok=True)

    print("\nScanning videos...")
    video_map = scan_videos(VIDEOS_ROOT)

    print("Scanning CSV files...")
    csv_map = scan_csv_files(CSV_ROOT)

    print(f"Found videos: {len(video_map)}")
    print(f"Found CSVs:   {len(csv_map)}")

    checkpoint = load_json(CHECKPOINT_JSON, default={"done": [], "results": {}})
    done = set(checkpoint.get("done", []))
    results = checkpoint.get("results", {})

    print(f"Already completed videos from checkpoint: {len(done)}")

    print("\nLoading TransNetV2 PyTorch model...")
    model = load_transnetv2_torch(PYTORCH_WEIGHTS_PATH, DEVICE)

    video_ids = sorted(video_map.keys())

    for video_id in tqdm(video_ids, desc="Processing videos"):
        if video_id in done:
            continue

        video_path = video_map[video_id]
        csv_path = csv_map.get(video_id)

        if csv_path is None:
            print(f"\n[SKIP] {video_id}: no matching CSV found.")
            continue

        try:
            print("\n" + "=" * 80)
            print(f"Processing: {video_id}")
            print(f"Video: {video_path}")
            print(f"CSV:   {csv_path}")

            fps = read_fps_from_video_csv(csv_path)
            print(f"FPS from CSV: {fps}")

            total_frames = get_total_frames_ffprobe(video_path)
            print(f"Total frames from ffprobe: {total_frames}")

            frames = load_video_frames_for_transnet(video_path)
            print(f"Frames loaded for TransNetV2: {frames.shape}")

            segments, single_predictions, many_predictions = transnet_predict_scenes_torch(
                model=model,
                frames=frames,
                threshold=THRESHOLD,
                device=DEVICE,
            )

            segments = remove_short_segments(
                segments=segments,
                min_scene_len=MIN_SCENE_LENGTH,
            )

            print(f"Segments detected: {len(segments)}")

            if len(segments) <= 1:
                print("[WARNING] Only one segment detected.")
                print("Try lowering THRESHOLD to 0.2 or 0.1 for debugging.")

            output_path = OUTPUT_JSON_DIR / f"{video_id}.json"
            save_json_atomic(segments, output_path)

            results[video_id] = str(output_path)
            done.add(video_id)

            checkpoint = {
                "done": sorted(done),
                "results": results,
            }
            save_json_atomic(checkpoint, CHECKPOINT_JSON)

            print(f"[DONE] {video_id}")
            print(f"Saved JSON: {output_path}")

            del frames
            del single_predictions
            del many_predictions
            if DEVICE.startswith("cuda"):
                torch.cuda.empty_cache()

        except Exception as e:
            print(f"\n[ERROR] {video_id}: {e}")
            save_error(
                error_log_path=ERROR_JSON,
                video_id=video_id,
                video_path=video_path,
                csv_path=csv_path,
                error=e,
            )
            continue

    print("\n========== Finished ==========")
    print(f"Output JSON dir: {OUTPUT_JSON_DIR}")
    print(f"Checkpoint JSON: {CHECKPOINT_JSON}")
    print(f"Error JSON:      {ERROR_JSON}")


if __name__ == "__main__":
    run_pipeline()
