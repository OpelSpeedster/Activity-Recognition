# Activity Recognition — repository facts and evaluation

This document supplements the existing README and reflects the code and data currently present in this repository.

## Implemented pipeline

The app is a Python video-analysis prototype. `main.py` reads a video file or webcam stream, estimates body keypoints with Ultralytics YOLO pose, and applies local rules for possible falls, fight-like movement, crowd density, and inactivity. Candidate events can be reviewed by Groq vision/text models and sent to a configured Telegram reviewer. The signals are not proof that an incident occurred; a person must review alerts.

Use the deterministic rule mode for a local run:

```bash
python -m venv .venv
# Activate the environment
python -m pip install -r requirements.txt
python main.py --source path/to/video.mp4 --agent rule
```

For a webcam, use `--source webcam --camera 0`. Optional API-based review and Telegram delivery require the values in `.env.example`. The `--agent llm` path is not a replacement for the local event rules. Review the existing README for CPU/GPU profiles and privacy notes.

## Metrics and current evidence

This repository includes:

- `eval/metrics.py` and `eval/run_eval.py` for event-based and fixed-window metrics against frame-labeled video.
- `eval/run_eval_synthetic.py` and hand-made keypoint scenarios for deterministic logic checks.
- `eval/LABELING_GUIDE.md` describing the real-video annotation format.

The synthetic run currently produces event macro-F1 **1.000** for the small set of generated examples (one fall and two fight events). This is only a test of selected rule logic on synthetic keypoints; it does not evaluate pose estimation, video input, camera footage, or real-world performance. It is not a model accuracy claim.

The repository contains annotation CSVs but no corresponding original test-video directory sufficient to reproduce a real-video result from this checkout. Consequently, no real-world precision, recall, F1, accuracy, false-alert rate, or alert delay is established for this project here. Do not copy the synthetic scores into a real-world performance claim.

To evaluate a real video, create a matching annotated CSV as described in `eval/LABELING_GUIDE.md`, then run:

```bash
python -m eval.run_eval --video path/to/clip.mp4 --labels eval/labels/clip.csv
```

Use held-out videos, preferably from the target camera, and report event-level metrics separately by class. A generated clip or test fixture is not a substitute for independently labeled footage.

## Offline checks

`python -m eval.run_eval_synthetic` runs the deterministic logic evaluation. The repository's `tests/` suite contains additional focused checks; install `requirements.txt` and `pytest` before running:

```bash
python -m pytest tests
```

These tests establish behavior for their fixtures only, not a field-performance percentage.
