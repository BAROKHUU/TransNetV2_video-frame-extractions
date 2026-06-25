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
OUTPUT_DIR = "/home/baokhuu/AIC/frames"
CHECKPOINT_PATH = "/home/baokhuu/AIC/checkpoint_frames_gpu_batch.json"

VIDEO_EXT = ".mp4"
JSON_EXT = ".json"

# RTX 3050 4GB: start with 1 or 2. Increase only if stable.
MAX_WORKERS = 2

# Try NVIDIA GPU decode first. If it fails, fallback to CPU automatically.
USE_GPU_DECODE = True

# If a video has many target frames, split the select filter into chunks.
# This avoids making a very long FFmpeg filter expression.
FRAMES_PER_FFMPEG_CALL = 800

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


def ffmpeg_supports_cuda():
    try:
        result = run_cmd(["ffmpeg", "-hide_banner", "-hwaccels"])
    except FileNotFoundError:
        return False

    text = (result.stdout + "\n" + result.stderr).lower()
    return "cuda" in text


def get_total_frames_ffprobe(video_path):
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
        result = run_cmd(cmd)
    except FileNotFoundError:
        return None

    if result.returncode != 0:
        return None

    text = result.stdout.strip()
    if text.isdigit():
        return int(text)

    return None


def chunk_list(values, chunk_size):
    for i in range(0, len(values), chunk_size):
        yield values[i:i + chunk_size]


def build_select_filter(frame_ids):
    # Example: select=eq(n\,10)+eq(n\,20)+eq(n\,30)
    expr = "+".join(f"eq(n\\,{int(frame_id)})" for frame_id in frame_ids)
    return f"select={expr}"


def extract_frames_batch_ffmpeg(video_path, frame_ids, output_dir, video_id, use_gpu=True):
    """
    Extract many exact frame numbers with ONE FFmpeg decode pass per chunk.

    This is much faster than starting FFmpeg once per frame. GPU mode uses
    NVIDIA NVDEC/CUDA for decode when your FFmpeg build supports it.

    Output names are exact original frame ids, e.g. 12345.jpg.
    """
    os.makedirs(output_dir, exist_ok=True)

    frame_ids = sorted(set(int(x) for x in frame_ids))
    if not frame_ids:
        return set()

    extracted = set()

    for chunk_index, chunk_frames in enumerate(chunk_list(frame_ids, FRAMES_PER_FFMPEG_CALL)):
        temp_dir = os.path.join(output_dir, f".tmp_extract_{os.getpid()}_{chunk_index}")
        if os.path.isdir(temp_dir):
            shutil.rmtree(temp_dir)
        os.makedirs(temp_dir, exist_ok=True)

        output_pattern = os.path.join(temp_dir, "selected_%06d.jpg")
        vf_expr = build_select_filter(chunk_frames)

        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel", "error",
        ]

        if use_gpu:
            # GPU decode through NVIDIA NVDEC/CUDA. The output JPEG still has to be
            # written on CPU/disk, so GPU usage may be brief, but CPU decode load drops.
            cmd += ["-hwaccel", "cuda"]
        else:
            cmd += ["-hwaccel", "none"]

        cmd += [
            "-i", video_path,
            "-vf", vf_expr,
            "-vsync", "0",
            "-q:v", "2",
            output_pattern,
        ]

        result = run_cmd(cmd)

        if result.returncode != 0:
            shutil.rmtree(temp_dir, ignore_errors=True)
            mode = "GPU" if use_gpu else "CPU"
            print(f"[{mode} FFMPEG FAILED] {video_id} chunk {chunk_index}")
            if result.stderr.strip():
                print(result.stderr.strip())
            return extracted

        selected_files = sorted(
            os.path.join(temp_dir, name)
            for name in os.listdir(temp_dir)
            if name.lower().endswith(".jpg")
        )

        if len(selected_files) != len(chunk_frames):
            print(
                f"[WARNING] {video_id} chunk {chunk_index}: "
                f"expected {len(chunk_frames)} frames, got {len(selected_files)}"
            )

        for src, frame_id in zip(selected_files, chunk_frames):
            dst = os.path.join(output_dir, f"{frame_id}.jpg")
            tmp_dst = dst + ".tmp.jpg"

            if os.path.exists(tmp_dst):
                os.remove(tmp_dst)

            shutil.move(src, tmp_dst)
            os.replace(tmp_dst, dst)
            extracted.add(frame_id)

        shutil.rmtree(temp_dir, ignore_errors=True)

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

    total_frames = get_total_frames_ffprobe(video_path)

    valid_frames = []
    for frame_id in sorted(target_frames):
        if frame_id in done_frames:
            continue
        if frame_id < 0:
            print(f"[SKIP] {video_id} frame {frame_id} < 0")
            continue
        if total_frames is not None and frame_id >= total_frames:
            print(f"[SKIP] {video_id} frame {frame_id} >= total frames {total_frames}")
            continue

        save_path = os.path.join(video_output_dir, f"{frame_id}.jpg")
        if os.path.exists(save_path) and os.path.getsize(save_path) > 0:
            done_frames.add(frame_id)
            continue

        valid_frames.append(frame_id)

    if total_frames is None:
        print(f"[START] {video_id}: {len(valid_frames)} frames to extract | total_frames: unknown")
    else:
        print(f"[START] {video_id}: {len(valid_frames)} frames to extract | total_frames: {total_frames}")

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
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    cuda_available = ffmpeg_supports_cuda()
    print("========== FFmpeg GPU Batch Frame Extraction ==========")
    print(f"JSON_DIR:        {JSON_DIR}")
    print(f"VIDEO_DIR:       {VIDEO_DIR}")
    print(f"OUTPUT_DIR:      {OUTPUT_DIR}")
    print(f"CHECKPOINT_PATH: {CHECKPOINT_PATH}")
    print(f"USE_GPU_DECODE:  {USE_GPU_DECODE}")
    print(f"FFmpeg CUDA:     {cuda_available}")
    print(f"MAX_WORKERS:     {MAX_WORKERS}")

    segments = load_all_segments_from_json_dir(JSON_DIR)
    checkpoint = load_checkpoint()

    print(f"Loaded {len(segments)} videos from JSON folder.")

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
