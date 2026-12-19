import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

# ---------------------------------------------------------------------------
# Configuration & Prompts
# ---------------------------------------------------------------------------
MODEL_ID = "google/siglip-so400m-patch14-384"

# Prompts tailored for stabilized 180-degree Colorado trail flow-state clips
POSITIVE_PROMPTS = [
    "This is a photo of a first person motorcycle view riding smoothly down a scenic mountain singletrack dirt trail through pine trees.",
    "This is a photo of an off-road dirt bike riding along a winding mountain ridge trail in Colorado under a clear sky.",
    "This is a photo of a smooth forest trail from a motorcycle helmet camera with dappled sunlight and green trees.",
]

NEGATIVE_PROMPTS = [
    "This is a photo of a parked motorcycle stopped on gravel or in a parking lot.",
    "This is a photo of a close up of dirt ground, rocks, or motorcycle handlebars looking straight down.",
    "This is a photo of an overexposed blurry white sky or dark unlit shadow.",
    "This is a photo of people standing around talking next to parked dirt bikes.",
]

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".insv"}


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"  # Works for both NVIDIA CUDA and AMD ROCm builds of PyTorch
    return "cpu"


def compute_motion_score(prev_gray: np.ndarray, curr_gray: np.ndarray) -> float:
    """
    Computes optical flow magnitude to verify steady forward movement.
    Returns a normalized score between 0.0 (stopped) and 1.0 (ideal flow speed).
    """
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray,
        curr_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )
    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    mean_mag = float(np.mean(mag))

    # Reject stopped/idling frames (mean pixel shift < 1.5px at 256px width)
    if mean_mag < 1.5:
        return 0.0
    # Soft cap very chaotic/violent camera shakes (> 25px shift per 0.5s)
    if mean_mag > 25.0:
        return 0.3
    # Sweet spot for smooth singletrack/ADV flow is roughly 3.0 to 15.0
    return min(1.0, mean_mag / 8.0)


@torch.no_grad()
def score_frames_siglip(
    frames_rgb: list[np.ndarray],
    model: AutoModel,
    processor: AutoProcessor,
    device: str,
    batch_size: int = 16,
) -> list[float]:
    """Runs SigLIP zero-shot scoring on a list of RGB frames."""
    all_texts = POSITIVE_PROMPTS + NEGATIVE_PROMPTS
    num_pos = len(POSITIVE_PROMPTS)
    scores = []

    for i in range(0, len(frames_rgb), batch_size):
        batch_imgs = [Image.fromarray(f) for f in frames_rgb[i : i + batch_size]]
        inputs = processor(
            text=all_texts,
            images=batch_imgs,
            padding="max_length",  # Required by SigLIP training spec
            return_tensors="pt",
        ).to(device)

        outputs = model(**inputs)
        # SigLIP uses independent sigmoid probabilities per prompt
        probs = torch.sigmoid(outputs.logits_per_image).cpu().numpy()

        for row in probs:
            pos_score = float(np.mean(row[:num_pos]))
            neg_score = float(np.mean(row[num_pos:]))
            # Combine positive match with negative penalty
            net_score = max(0.0, pos_score - (0.75 * neg_score))
            scores.append(net_score)

    return scores


def extract_best_windows(
    timestamps: list[float],
    combined_scores: list[float],
    clip_duration: float,
    min_score: float,
    top_k: int,
) -> list[dict]:
    """Finds non-overlapping peak windows of `clip_duration` seconds."""
    if not timestamps:
        return []

    sample_interval = timestamps[1] - timestamps[0] if len(timestamps) > 1 else 1.0
    window_samples = max(1, int(round(clip_duration / sample_interval)))

    if len(combined_scores) < window_samples:
        return []

    # Compute sliding window average score
    kernel = np.ones(window_samples) / window_samples
    window_avgs = np.convolve(combined_scores, kernel, mode="valid")

    candidates = []
    for idx, avg_score in enumerate(window_avgs):
        if avg_score >= min_score:
            start_t = round(timestamps[idx], 2)
            end_t = round(start_t + clip_duration, 2)
            candidates.append(
                {
                    "start": start_t,
                    "end": end_t,
                    "score": round(float(avg_score), 4),
                }
            )

    # Sort highest score first and greedily remove overlapping segments
    candidates.sort(key=lambda x: x["score"], reverse=True)
    selected = []
    for cand in candidates:
        overlaps = any(
            not (cand["end"] <= kept["start"] or cand["start"] >= kept["end"])
            for kept in selected
        )
        if not overlaps:
            selected.append(cand)
        if len(selected) >= top_k:
            break

    # Sort chronologically for easy review in your JS player
    selected.sort(key=lambda x: x["start"])
    return selected


def process_video(
    video_path: Path,
    model: AutoModel,
    processor: AutoProcessor,
    device: str,
    sample_fps: float,
    clip_duration: float,
    min_score: float,
    top_k: int,
) -> list[dict]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Warning: Could not open {video_path}")
        return []

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_step = max(1, int(round(native_fps / sample_fps)))

    timestamps = []
    rgb_frames = []
    motion_scores = []
    prev_gray = None

    frame_idx = 0
    while True:
        # Use grab() to skip intermediate 4K frames rapidly without decoding them
        grabbed = cap.grab()
        if not grabbed:
            break

        if frame_idx % frame_step == 0:
            ret, frame = cap.retrieve()
            if not ret:
                break

            t_sec = frame_idx / native_fps

            # Downscale small for optical flow (fast) and 384x384 for SigLIP
            small_gray = cv2.cvtColor(
                cv2.resize(frame, (256, 144)), cv2.COLOR_BGR2GRAY
            )
            if prev_gray is None:
                m_score = 0.5
            else:
                m_score = compute_motion_score(prev_gray, small_gray)
            prev_gray = small_gray

            siglip_rgb = cv2.cvtColor(
                cv2.resize(frame, (384, 384)), cv2.COLOR_BGR2RGB
            )

            timestamps.append(t_sec)
            rgb_frames.append(siglip_rgb)
            motion_scores.append(m_score)

        frame_idx += 1

    cap.release()

    if not rgb_frames:
        return []

    visual_scores = score_frames_siglip(rgb_frames, model, processor, device)

    # Combine visual aesthetics (70%) + steady forward motion (30%)
    # If motion is 0.0 (bike is stopped), zero out the frame completely
    combined = [
        0.0 if m == 0.0 else (0.7 * v + 0.3 * m)
        for v, m in zip(visual_scores, motion_scores)
    ]

    return extract_best_windows(
        timestamps=timestamps,
        combined_scores=combined,
        clip_duration=clip_duration,
        min_score=min_score,
        top_k=top_k,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Scan riding videos and extract flow-state clip timecodes."
    )
    parser.add_argument(
        "--input_dir", type=str, required=True, help="Folder containing video files"
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default="suggested_clips.json",
        help="Output JSON path",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=45.0,
        help="Target clip duration in seconds (e.g., 30, 45, 60)",
    )
    parser.add_argument(
        "--sample_fps",
        type=float,
        default=1.0,
        help="Frames per second to analyze (1.0 = 1 frame/sec)",
    )
    parser.add_argument(
        "--min_score",
        type=float,
        default=0.25,
        help="Minimum quality score threshold (0.0 to 1.0)",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Max number of clips to extract per video file",
    )
    args = parser.parse_args()

    input_path = Path(args.input_dir)
    video_files = sorted(
        p for p in input_path.rglob("*") if p.suffix.lower() in VIDEO_EXTENSIONS
    )

    if not video_files:
        print(f"No video files found in {input_path}")
        return

    device = get_device()
    print(f"Loading {MODEL_ID} on {device}...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).to(device).eval()

    results = []
    for vid in tqdm(video_files, desc="Scanning videos"):
        clips = process_video(
            video_path=vid,
            model=model,
            processor=processor,
            device=device,
            sample_fps=args.sample_fps,
            clip_duration=args.duration,
            min_score=args.min_score,
            top_k=args.top_k,
        )
        if clips:
            results.append({"file": str(vid.resolve()), "clips": clips})

    out_path = Path(args.output_json)
    out_path.write_text(json.dumps(results, indent=2))
    total_clips = sum(len(item["clips"]) for item in results)
    print(f"\nDone! Found {total_clips} clips across {len(results)} videos.")
    print(f"Saved timecodes to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
