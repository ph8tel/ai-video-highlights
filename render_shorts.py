import argparse
import json
import subprocess
from pathlib import Path


def build_ffmpeg_command(
    input_file: Path,
    output_file: Path,
    start: float,
    end: float,
    font_path: str,
    use_vaapi: bool = False,
) -> list[str]:
    duration = round(end - start, 3)

    # 1. Center-crop any aspect ratio (e.g., 16:9 4K) to a clean 9:16 vertical slice,
    #    then scale to standard YouTube Shorts resolution (1080x1920).
    crop_and_scale = "crop=ih*(9/16):ih:(iw-ow)/2:0,scale=1080:1920:flags=lanczos"

    # 2. Minimalist countdown timer in the top-right corner (MM:SS format).
    #    Calculates remaining seconds = duration - t, formats cleanly with drawtext.
    mins_expr = f"%{{eif\\:floor(({duration}-t)/60)\\:d\\:2}}"
    secs_expr = f"%{{eif\\:mod(ceil({duration}-t)\\,60)\\:d\\:2}}"
    timer_text = f"{mins_expr}\\:{secs_expr}"

    drawtext = (
        f"drawtext=fontfile='{font_path}':"
        f"text='{timer_text}':"
        f"fontcolor=white@0.85:"
        f"fontsize=44:"
        f"x=w-tw-60:"
        f"y=90:"
        f"shadowcolor=black@0.65:"
        f"shadowx=2:"
        f"shadowy=2"
    )

    vf_chain = f"{crop_and_scale},{drawtext}"

    # Fast input seeking (-ss before -i) jumps directly to the keyframe near `start`
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-stats",
        "-ss",
        str(start),
        "-t",
        str(duration),
        "-i",
        str(input_file),
    ]

    if use_vaapi:
        # Optional hardware-accelerated H.264 encoding for AMD GPUs on Ubuntu
        cmd.extend(
            [
                "-vaapi_device",
                "/dev/dri/renderD128",
                "-vf",
                f"{vf_chain},format=nv12,hwupload",
                "-c:v",
                "h264_vaapi",
                "-qp",
                "20",
            ]
        )
    else:
        # High-quality CPU x264 encoding (best visual quality for fine foliage/trails)
        cmd.extend(
            [
                "-vf",
                vf_chain,
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
            ]
        )

    # Preserve crisp 3" titanium exhaust audio at high bitrate
    cmd.extend(
        [
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-movflags",
            "+faststart",
            str(output_file),
        ]
    )

    return cmd


def main():
    parser = argparse.ArgumentParser(
        description="Batch render 9:16 YouTube Shorts with a countdown timer from JSON."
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
            print(
                f"[{rendered_count}/{total_clips}] Rendering {out_name} ({start}s -> {end}s)..."
            )

            cmd = build_ffmpeg_command(
                input_file=src_path,
                output_file=out_path,
                start=start,
                end=end,
                font_path=str(font_path),
                use_vaapi=args.vaapi,
            )

            result = subprocess.run(cmd)
            if result.returncode != 0:
                print(f"Error rendering {out_name}")

    print(f"\nFinished! Rendered {rendered_count} Shorts to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
