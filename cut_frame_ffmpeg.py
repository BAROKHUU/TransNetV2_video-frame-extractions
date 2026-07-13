import os
import json
import time
import shutil
import threading
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

# =====================
# CONFIG
# =====================

JSON_DIR = "/home/baokhuu/AIC/scene_segments_pytorch"
VIDEO_DIR = "/home/baokhuu/AIC/Videos"
OUTPUT_DIR = "/home/baokhuu/AIC/frames_webp"
CHECKPOINT_PATH = "/home/baokhuu/AIC/checkpoint_frames_webp.json"

VIDEO_EXT = ".mp4"
JSON_EXT = ".json"

MAX_WORKERS = 2
USE_GPU_DECODE = True

# Smaller chunk = starts faster and safer if interrupted.
# Larger chunk = fewer ffmpeg calls but slower startup per chunk.
FRAMES_PER_FFMPEG_CALL = 300

WEBP_QUALITY = 75
WEBP_COMPRESSION_LEVEL = 6

checkpoint_lock = threading.Lock()


# =====================
# CHECKPOINT
# =====================

def load_checkpoint():
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_checkpoint_unlocked(checkpoint):
    tmp_path = CHECKPOINT_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(checkpoint, f, indent=4)
    os.replace(tmp_path, CHECKPOINT_PATH)


# =====================
# PATH / JSON LOGIC
# =====================

def normalize_video_id(filename_or_id):
    base = os.path.basename(str(filename_or_id))
    return os.path.splitext(base)[0]


def get_video_group(video_id):
    return video_id.split("_")[0]


def get_video_path(video_id):
    group = get_video_group(video_id)
    return os.path.join(VIDEO_DIR, group, video_id + VIDEO_EXT)


def load_all_segments_from_json_dir(json_dir):
    segments = {}

    if not os.path.isdir(json_dir):
        raise FileNotFoundError(f"JSON_DIR does not exist: {json_dir}")

    json_files = sorted(f for f in os.listdir(json_dir) if f.lower().endswith(JSON_EXT))

    if not json_files:
        raise FileNotFoundError(f"No .json files found in: {json_dir}")

    for json_name in json_files:
        json_path = os.path.join(json_dir, json_name)

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            video_id = normalize_video_id(json_name)
            segments[video_id] = data
            continue

        if isinstance(data, dict):
            for key, value in data.items():
                video_id = normalize_video_id(key)
                segments[video_id] = value
            continue

        print(f"[SKIP JSON] Unsupported format: {json_path}")

    return segments


# =====================
# FRAME LOGIC
# =====================

def get_target_frames(scene):
    start = int(scene["start_frame"])
    end = int(scene["end_frame"])
    middle = (start + end) // 2
    return sorted(set([start, middle, end]))


def run_cmd(cmd):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def check_ffmpeg():
    try:
        result = run_cmd(["ffmpeg", "-version"])
    except FileNotFoundError:
        raise RuntimeError("ffmpeg not found in PATH.")

    if result.returncode != 0:
        raise RuntimeError("Cannot run ffmpeg.")


def check_libwebp():
    result = run_cmd(["ffmpeg", "-hide_banner", "-encoders"])
    text = (result.stdout + "\n" + result.stderr).lower()
    if "libwebp" not in text:
        raise RuntimeError("Your FFmpeg does not support libwebp.")


def ffmpeg_supports_cuda():
    try:
        result = run_cmd(["ffmpeg", "-hide_banner", "-hwaccels"])
    except FileNotFoundError:
        return False

    text = (result.stdout + "\n" + result.stderr).lower()
    return "cuda" in text


def chunk_list(values, chunk_size):
    for i in range(0, len(values), chunk_size):
        yield values[i:i + chunk_size]


def build_select_filter(frame_ids):
    expr = "+".join(f"eq(n\\,{int(frame_id)})" for frame_id in frame_ids)
    return f"select={expr}"


def extract_frames_batch_ffmpeg(video_path, frame_ids, output_dir, video_id, use_gpu=True):
    """
    Fast and safer WebP extraction:
    - No ffprobe total-frame counting.
    - No .tmp_extract folder.
    - FFmpeg writes directly as original frame_id.webp.
    - If interrupted, already written images remain in the final output folder.
    """
    os.makedirs(output_dir, exist_ok=True)

    frame_ids = sorted(set(int(x) for x in frame_ids))
    if not frame_ids:
        return set()

    extracted = set()

    for chunk_index, chunk_frames in enumerate(chunk_list(frame_ids, FRAMES_PER_FFMPEG_CALL)):
        vf_expr = build_select_filter(chunk_frames)
        output_pattern = os.path.join(output_dir, "%d.webp")

        print(
            f"[FFMPEG] {video_id} chunk {chunk_index}: "
            f"extracting {len(chunk_frames)} frames "
            f"({chunk_frames[0]} -> {chunk_frames[-1]})"
        )

        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel", "error",
        ]

        if use_gpu:
            cmd += ["-hwaccel", "cuda"]
        else:
            cmd += ["-hwaccel", "none"]

        cmd += [
            "-i", video_path,

            # setpts=N makes output PTS equal to original frame index.
            # frame_pts=1 then uses that PTS value as filename.
            "-vf", f"settb=expr=1/1,setpts=N,{vf_expr}",
            "-vsync", "0",
            "-frame_pts", "1",

            "-c:v", "libwebp",
            "-quality", str(WEBP_QUALITY),
            "-compression_level", str(WEBP_COMPRESSION_LEVEL),
            output_pattern,
        ]

        result = run_cmd(cmd)

        if result.returncode != 0:
            mode = "GPU" if use_gpu else "CPU"
            print(f"[{mode} FFMPEG FAILED] {video_id} chunk {chunk_index}")
            if result.stderr.strip():
                print(result.stderr.strip())
            return extracted

        for frame_id in chunk_frames:
            save_path = os.path.join(output_dir, f"{frame_id}.webp")
            if os.path.exists(save_path) and os.path.getsize(save_path) > 0:
                extracted.add(frame_id)

    return extracted


# =====================
# PROCESS ONE VIDEO
# =====================

def process_video(video_id, scenes, checkpoint, cuda_available):
    video_path = get_video_path(video_id)
    group = get_video_group(video_id)

    video_output_dir = os.path.join(OUTPUT_DIR, group, video_id)
    os.makedirs(video_output_dir, exist_ok=True)

    if not os.path.exists(video_path):
        print(f"[MISSING VIDEO] {video_path}")
        return

    done_frames = set(int(x) for x in checkpoint.get(video_id, []))

    target_frames = set()
    for scene in scenes:
        try:
            target_frames.update(get_target_frames(scene))
        except Exception as e:
            print(f"[BAD SCENE] {video_id}: {e} | scene = {scene}")

    valid_frames = []
    for frame_id in sorted(target_frames):
        if frame_id in done_frames:
            continue
        if frame_id < 0:
            print(f"[SKIP] {video_id} frame {frame_id} < 0")
            continue

        save_path = os.path.join(video_output_dir, f"{frame_id}.webp")
        if os.path.exists(save_path) and os.path.getsize(save_path) > 0:
            done_frames.add(frame_id)
            continue

        valid_frames.append(frame_id)

    print(f"[START] {video_id}: {len(valid_frames)} frames to extract")

    if not valid_frames:
        with checkpoint_lock:
            checkpoint[video_id] = sorted(done_frames)
            save_checkpoint_unlocked(checkpoint)
        print(f"[DONE] {video_id} already complete")
        return

    extracted = set()

    if USE_GPU_DECODE and cuda_available:
        print(f"[GPU DECODE] {video_id}: trying FFmpeg CUDA/NVDEC")
        extracted = extract_frames_batch_ffmpeg(
            video_path=video_path,
            frame_ids=valid_frames,
            output_dir=video_output_dir,
            video_id=video_id,
            use_gpu=True,
        )

    missing_after_gpu = [x for x in valid_frames if x not in extracted]

    if missing_after_gpu:
        if USE_GPU_DECODE and cuda_available:
            print(f"[CPU FALLBACK] {video_id}: extracting {len(missing_after_gpu)} remaining frames")
        else:
            print(f"[CPU DECODE] {video_id}: FFmpeg CUDA unavailable or disabled")

        extracted_cpu = extract_frames_batch_ffmpeg(
            video_path=video_path,
            frame_ids=missing_after_gpu,
            output_dir=video_output_dir,
            video_id=video_id,
            use_gpu=False,
        )
        extracted.update(extracted_cpu)

    done_frames.update(extracted)

    with checkpoint_lock:
        checkpoint[video_id] = sorted(done_frames)
        save_checkpoint_unlocked(checkpoint)

    failed = [x for x in valid_frames if x not in extracted]
    if failed:
        print(f"[FAILED] {video_id}: {len(failed)} frames failed. First examples: {failed[:10]}")
    else:
        print(f"[DONE] {video_id}")


# =====================
# MAIN
# =====================

def main():
    check_ffmpeg()
    check_libwebp()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    cuda_available = ffmpeg_supports_cuda()

    print("========== Fast FFmpeg WebP Frame Extraction ==========")
    print(f"JSON_DIR:               {JSON_DIR}")
    print(f"VIDEO_DIR:              {VIDEO_DIR}")
    print(f"OUTPUT_DIR:             {OUTPUT_DIR}")
    print(f"CHECKPOINT_PATH:        {CHECKPOINT_PATH}")
    print(f"USE_GPU_DECODE:         {USE_GPU_DECODE}")
    print(f"FFmpeg CUDA:            {cuda_available}")
    print(f"MAX_WORKERS:            {MAX_WORKERS}")
    print(f"FRAMES_PER_CALL:        {FRAMES_PER_FFMPEG_CALL}")
    print(f"WEBP_QUALITY:           {WEBP_QUALITY}")
    print(f"WEBP_COMPRESSION_LEVEL: {WEBP_COMPRESSION_LEVEL}")

    print("[LOAD] Loading scene JSON files...")
    segments = load_all_segments_from_json_dir(JSON_DIR)
    checkpoint = load_checkpoint()
    print(f"[LOAD] Loaded {len(segments)} videos from JSON folder.")

    start_time = time.time()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [
            executor.submit(process_video, video_id, scenes, checkpoint, cuda_available)
            for video_id, scenes in segments.items()
        ]

        for future in as_completed(futures):
            future.result()

    print("All done.")
    print(f"Time: {time.time() - start_time:.2f} seconds")


if __name__ == "__main__":
    main()
