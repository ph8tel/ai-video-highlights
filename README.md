# ai-video-highlights

# req's
``pip install opencv-python-headless transformers pillow numpy tqdm sentencepiece protobuf``

## Find clips woth flow
1. The Scanner Script (find_flow_clips.py)

Save this script to your project folder and run it with python find_flow_clips.py --input_dir /path/to/your/videos.

## Batch Render

1. The Batch Render Script (render_shorts.py)

Save this file in your project folder and run it with python render_shorts.py --input_json approved_clips.json --output_dir ./rendered_shorts.

## Run it
```python find_flow_clips.py \
  --input_dir /path/to/your/videos \
  --output_json suggested_clips.json \
  --duration 45 \
  --sample_fps 1.0 \
  --min_score 0.25 \
  --top_k 5 \
&& python render_shorts.py \
  --input_json suggested_clips.json \
  --output_dir ./rendered_shorts \
  --vaapi
  ```
## Why these settings
• Monospace Font (DejaVuSansMono.ttf): Using a fixed-width monospace font (pre-installed on Ubuntu 24.04) prevents the countdown digits from jittering horizontally as numbers change from 1 to 0.

• ceil() on the Seconds Counter: Using ceil(duration - t) ensures a 45-second clip starts cleanly at 00:45 on frame one and ticks down to 00:00 right as the video ends, rather than immediately dropping to 00:44 on the first millisecond.

• Fast Seeking (-ss before -i): Placing -ss before the input file tells FFmpeg to jump directly to the nearest keyframe in your 4K source file instead of decoding all the preceding gigabytes of video, keeping batch exports fast.

• High Audio Bitrate (-b:a 256k): Preserves the low-end thump and crispness of your 3-inch titanium race exhaust without metallic AAC compression artifacts.

• Optional Hardware Acceleration (--vaapi): By default, the script uses CPU libx264 at -crf 18, which handles fast-moving pine needles and dappled forest light with zero blockiness. If you want faster overnight batches on your AMD GPU, pass the --vaapi flag.

## Key Performance & Tuning Notes

• Fast 4K Seeking (cap.grab()): Decoding every frame of 4K footage in Python is slow. Using cap.grab() skips the heavy video decompression step on frames we don't need and only runs cap.retrieve() once per second (--sample_fps 1.0), making it drastically faster on large multi-terabyte drives.

• Tuning --min_score: Because SigLIP outputs raw sigmoid probabilities rather than normalized percentages, 0.25 to 0.40 is typically a strong net score after subtracting the negative prompts. Run it on a small test folder of 2–3 videos first to check the score range on your specific 180° lens framing.

• Reframing 180° Footage: If your raw files are side-by-side equirectangular or wide fisheye before cropping, you can slice the center crop (frame[:, w//4 : 3*w//4]) right before cv2.resize(frame, (384, 384)) so SigLIP evaluates the exact 9:16 vertical slice your Shorts viewers will see.
