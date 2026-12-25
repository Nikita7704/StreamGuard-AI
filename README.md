# StreamGuard AI

**Real-time sensitive text redaction for Windows applications.** StreamGuard AI reads text in a selected window and covers sensitive values in a delayed preview. All inference runs locally on CPU or NVIDIA GPU.

![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB) ![OpenCV](https://img.shields.io/badge/OpenCV-5.1-5C3EE8) ![RapidOCR](https://img.shields.io/badge/RapidOCR-3.6-00796B) ![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-CUDA-476A22) ![Windows x64](https://img.shields.io/badge/Windows-x64-0078D4)

> **Use fictional data for demos.** This experimental preview can miss brief or moving text. It does not change the original window or protect other capture software, so it is not safe for unsupervised live broadcasting.

## Demo

https://github.com/user-attachments/assets/3bca6dff-6a86-4823-a69b-1a8597b8a902

[Download the demo video (MP4)](https://github.com/Nikita7704/StreamGuard-AI/raw/refs/heads/main/docs/assets/StreamGuard-AI-Demo.mp4).

## What viewers see

Use the preview to demonstrate a checkout form, record a software tutorial or walk through a support ticket while keeping surrounding instructions readable.

| Example input | Intended preview |
| --- | --- |
| Email: demo@example.org | Email: ████████████ |
| Phone: +1 202 555 0147 | Phone: ████████████ |
| Score: 150000 | Score: 150000 |

## How it works

```mermaid
flowchart TD
    A[Windows Graphics Capture] --> B[Native frames]
    B --> C[Background OCR<br/>RapidOCR and ONNX Runtime]
    B --> D[Delayed frame buffer]
    C --> E[Pattern and label matching]
    E --> F[Polygon masks]
    D --> G[Frame selection and mask tracking]
    F --> G
    G --> H[OpenCV redacted preview]
```

The matcher uses nearby labels to distinguish phone numbers from scores and order IDs. It also checks emails, payment cards, Indian PANs, explicit usernames and custom keywords. Character coordinates let the renderer mask individual values on the same line and follow tilted text. Fixed regions can cover known fields.

Both modes use a two-second buffer by default. The buffer gives later scans time to protect earlier frames before display.

| Playback mode | What you see |
| --- | --- |
| Strict (`--mode strict`) | Only OCR-inspected frames. Slow scans can make the preview choppy. |
| Smooth (default with `--privacy`) | More frequent updates with masks tracked between scans. Short-lived values can slip through. |

## Quick start

On Windows x64 with Python 3.13, open a visible Notepad window and type `Email: demo@example.org`. Run these commands in PowerShell from the project root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe preview.py --window "Notepad" --privacy
```

Press **Q** or **Esc** in the preview to exit. Add `--mode strict` for inspected frames only. Omitting `--privacy` disables OCR.

## Measured results

Tests ran on an RTX 3060 Laptop GPU. Screenshot scores use a 0.50 intersection-over-union threshold for matching masks to annotated regions.

| Evaluation | Result |
| --- | --- |
| ScreenLeak independent sample · 30 screenshots | **89.29% recall** (25/28 targets), 76.92% F1 |
| WebPII development set · 1,646 screenshots | 61.65% F1 |
| OCR optimization on WebPII | **16.6% lower mean scan time**, with identical masks on all 1,646 images |
| Synthetic 720p Smooth playback | **30 unique FPS** during continuous motion and 17.33 during dense scrolling |

In a separate synthetic video test, Smooth covered **99.82% of sensitive text pixels** but exposed part of **5 of 54 events**, including all three single-frame flashes. These results do not establish live broadcast safety.

## Future scope

- Improve tracking during rapid motion and reduce exposure between OCR scans.
- Expand multilingual detection and test more applications with realistic background text.
- Add an OBS output with synchronized audio and a manual emergency mask.

[Usage and GPU setup](USAGE.md) · [Development history](PROGRESS.md) · [Full evaluation report](evaluation/RESULTS.md)
