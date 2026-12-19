#!/usr/bin/env python3
"""Render vertical 9:16 YouTube Shorts with a countdown timer and 1s/word reset hook."""

from __future__ import annotations

import argparse
from enum import Enum
import json
from pathlib import Path
import random
import subprocess


class ResetPhrase(str, Enum):
    STOP_SCROLL = "Stop scrolling reset your eyes"
    FORWARD_MOTION = "forward motion mental reset"
    HORIZON_BREATH = "Breathe watch the horizon"
    OPTICAL_RESET = "Optical flow mental reset"
    UNCLENCH = "Unclench your jaw just ride"


def _escape_drawtext(value: str) -> str:
    """Escape characters that have special meaning inside FFmpeg drawtext options."""
    return (
        value.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace(",", "\\,")
        .replace("%", "\\%")
    )


def build_word_sequence_filters(
    phrase: str,
    font_path: str,
    seconds_per_word: float = 1.0,
    y_expr: str = "h*0.34",
    fontsize: int = 72,
) -> list[str]:
    """Split a phrase on spaces and return one drawtext filter per word (1s default)."""
    words = [w for w in phrase.split() if w]
    safe_font = _escape_drawtext(font_path)
    filters: list[str] = []

    for i, word in enumerate(words):
        t0 = round(i * seconds_per_word, 3)
        t1 = round((i + 1) * seconds_per_word, 3)
        safe_word = _escape_drawtext(word)

        filters.append(
            f"drawtext=fontfile='{safe_font}':"
            f"text='{safe_word}':"
            f"fontcolor=white:"
            f"fontsize={fontsize}:"
            f"x=(w-tw)/2:"
            f"y={y_expr}:"
            f"shadowcolor=black@0.8:"
            f"shadowx=3:"
            f"shadowy=3:"
            f"enable='between(t,{t0},{t1})'"
        )

    return filters


def build_ffmpeg_command(
    input_file: Path,
    output_file: Path,
    start: float,
    end: float,
    font_path: str,
    phrase: str = "",
    seconds_per_word: float = 1.0,
    use_vaapi: bool = False,
    vaapi_device: str = "/dev/dri/renderD128",
) -> list[str]:
    duration = round(end - start, 3)
    safe_font = _escape_drawtext(font_path)

    # 1. Center-crop to 9:16 and scale to 1080x1920
    crop_and_scale = "crop=ih*(9/16):ih:(iw-ow)/2:0,scale=1080:1920:flags=lanczos"

    # 2. Countdown timer (top-right)
    # Calculates remaining seconds = duration - t, formatted as MM:SS.
    mins_expr = f"%{{eif\\:floor(({duration}-t)/60)\\:d\\:2}}"
    secs_expr = f"%{{eif\\:mod(ceil({duration}-t)\\,60)\\:d\\:2}}"
    timer_text = f"{mins_expr}\\:{secs_expr}"
    timer_drawtext = (
        f"drawtext=fontfile='{safe_font}':"
        f"text='{timer_text}':"
        f"fontcolor=white@0.85:"
        f"fontsize=44:"
        f"x=w-tw-60:"
        f"y=90:"
        f"shadowcolor=black@0.65:"
        f"shadowx=2:"
        f"shadowy=2"
    )

    # 3. Optional 1-word-per-second hook above the horizon line
    word_filters: list[str] = []
    if phrase.strip():
        word_filters = build_word_sequence_filters(
            phrase=phrase,
            font_path=font_path,
            seconds_per_word=seconds_per_word,
            y_expr="h*0.34",
            fontsize=72,
        )

    vf_chain = ",".join([crop_and_scale, timer_drawtext, *word_filters])

    cmd: list[str] = [
        "ffmpeg",
        "-y",
        "-ss",
        str(start),
        "-t",
        str(duration),
        "-i",
        str(input_file),
    ]

    if use_vaapi:
        cmd.extend(
            [
                "-vaapi_device",
                vaapi_device,
                "-vf",
                f"{vf_chain},format=nv12,hwupload",
                "-c:v",
                "h264_vaapi",
                "-qp",
                "22",
            ]
        )
    else:
        cmd.extend(
            [
                "-vf",
                vf_chain,
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "20",
            ]
        )

    cmd.extend(
        [
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            str(output_file),
        ]
    )
    return cmd


def select_phrase(
    mode: str,
    clip_index: int,
    rng: random.Random,
) -> str:
    phrases = [p.value for p in ResetPhrase]
    if mode == "none" or not phrases:
        return ""
    if mode == "random":
        return rng.choice(phrases)
    return phrases[(clip_index - 1) % len(phrases)]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render vertical Shorts from suggested_clips.json"
    )
    parser.add_argument(
        "--input_json",
        type=str,
        default="suggested_clips.json",
        help="Path to JSON file containing file paths and start/end timestamps",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./rendered_shorts",
        help="Directory where rendered MP4 Shorts will be saved",
    )
    parser.add_argument(
        "--font",
        type=str,
        default="/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        help="Path to a .ttf monospace font file on your system",
    )
    parser.add_argument(
        "--vaapi",
        action="store_true",
        help="Use AMD VAAPI hardware encoding (/dev/dri/renderD128) for faster exports",
    )
    parser.add_argument(
        "--vaapi_device",
        type=str,
        default="/dev/dri/renderD128",
        help="VAAPI render node path",
    )
    parser.add_argument(
        "--phrase_mode",
        choices=("cycle", "random", "none"),
        default="cycle",
        help="How to pick the opening 1-word-per-second reset phrase",
    )
    parser.add_argument(
        "--word_seconds",
        type=float,
        default=1.0,
        help="Duration in seconds each word stays on screen",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed when --phrase_mode random is used",
    )
    args = parser.parse_args()

    json_path = Path(args.input_json)
    if not json_path.exists():
        print(f"Error: JSON file not found at {json_path}")
        return

    font_path = Path(args.font)
    if not font_path.exists():
        print(f"Warning: Font not found at {font_path}. FFmpeg drawtext may fail.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = json.loads(json_path.read_text())
    total_clips = sum(len(entry.get("clips", [])) for entry in entries)
    print(f"Found {total_clips} clips across {len(entries)} source videos.\n")

    rng = random.Random(args.seed)
    rendered_count = 0

    for entry in entries:
        src_path = Path(entry["file"])
        if not src_path.exists():
            print(f"Skipping missing source file: {src_path}")
            continue

        for idx, clip in enumerate(entry.get("clips", []), start=1):
            start = float(clip["start"])
            end = float(clip["end"])
            if end <= start:
                continue

            out_name = f"{src_path.stem}_short_{idx:02d}_{int(start)}s.mp4"
            out_path = out_dir / out_name
            rendered_count += 1

            phrase = select_phrase(args.phrase_mode, rendered_count, rng)
            print(
                f"[{rendered_count}/{total_clips}] Rendering {out_name} "
                f"({start}s -> {end}s) | hook={phrase!r}"
            )

            cmd = build_ffmpeg_command(
                input_file=src_path,
                output_file=out_path,
                start=start,
                end=end,
                font_path=str(font_path),
                phrase=phrase,
                seconds_per_word=args.word_seconds,
                use_vaapi=args.vaapi,
                vaapi_device=args.vaapi_device,
            )
            result = subprocess.run(cmd)
            if result.returncode != 0:
                print(f"Error rendering {out_name}")

    print(f"\nFinished! Rendered {rendered_count} Shorts to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
