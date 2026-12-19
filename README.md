# ai-video-highlights

# req's
``pip install opencv-python-headless transformers pillow numpy tqdm``

## Find clips woth flow
1. The Scanner Script (find_flow_clips.py)

Save this script to your project folder and run it with python find_flow_clips.py --input_dir /path/to/your/videos.
## Batch Render

1. The Batch Render Script (render_shorts.py)

Save this file in your project folder and run it with python render_shorts.py --input_json approved_clips.json --output_dir ./rendered_shorts.

## Key Performance & Tuning Notes

• Fast 4K Seeking (cap.grab()): Decoding every frame of 4K footage in Python is slow. Using cap.grab() skips the heavy video decompression step on frames we don't need and only runs cap.retrieve() once per second (--sample_fps 1.0), making it drastically faster on large multi-terabyte drives.

• Tuning --min_score: Because SigLIP outputs raw sigmoid probabilities rather than normalized percentages, 0.25 to 0.40 is typically a strong net score after subtracting the negative prompts. Run it on a small test folder of 2–3 videos first to check the score range on your specific 180° lens framing.

• Reframing 180° Footage: If your raw files are side-by-side equirectangular or wide fisheye before cropping, you can slice the center crop (frame[:, w//4 : 3*w//4]) right before cv2.resize(frame, (384, 384)) so SigLIP evaluates the exact 9:16 vertical slice your Shorts viewers will see.
