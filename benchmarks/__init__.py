"""Shared synthetic inputs and resource sampling for local benchmarks."""

import ctypes
import subprocess

import cv2
import numpy as np


def working_set() -> float:
    """Read the current process working set in MiB on 64-bit Windows."""
    # PROCESS_MEMORY_COUNTERS starts with two DWORDs, then peak and current working set.
    counters = (ctypes.c_size_t * 12)()
    if ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.c_void_p(-1), ctypes.byref(counters), ctypes.sizeof(counters)
    ):
        return counters[2] / 2**20
    return 0


def start_gpu_monitor() -> subprocess.Popen | None:
    """Sample every half second if the NVIDIA utility is available."""
    try:
        return subprocess.Popen(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
             "--format=csv,noheader,nounits", "-lms", "500"],
            stdout=subprocess.PIPE,
            text=True,
        )
    except OSError:
        return None


def report_gpu(monitor: subprocess.Popen | None, label: str) -> None:
    if monitor is None:
        return
    monitor.terminate()
    samples = []
    for line in monitor.communicate()[0].splitlines():
        fields = line.split(",")
        if len(fields) == 2 and all(value.strip().isdigit() for value in fields):
            samples.append(tuple(map(int, fields)))
    if samples:
        memory, usage = zip(*samples)
        print(label, max(memory), round(np.mean(usage), 1))


SAMPLES = [
    ("email", "demo@example.org"),
    ("international", "+1 202 555 0147"),
    ("card", "4111 1111 1111 1111"),
    ("keywords", "Project Orchid"),
    ("ordinary", "Today is sunny"),
]


def fixture():
    image = np.full((400, 860, 4), 255, np.uint8)
    for index, (_, text) in enumerate(SAMPLES):
        cv2.putText(image, text, (40, 60 + index * 75), cv2.FONT_HERSHEY_SIMPLEX,
                    1.35, (0, 0, 0, 255), 2, cv2.LINE_AA)
    return image


def scenario(i, stress=False):
    """Three four-second segments. Truth classes 1 ordinary, 2 private, 3 partial."""
    phase, tick = divmod(i, 120)
    paper = 240 if phase != 1 else 35
    image = np.full((720, 1280, 4), paper, np.uint8)
    image[:, :, 3] = 255
    truth = np.zeros(image.shape[:2], np.uint8)
    expected = np.zeros_like(truth)

    def text(s, x, y, kind=1, size=0.84):
        if not s:
            return
        w, h = cv2.getTextSize(s, 0, size, 2)[0]
        ink = np.zeros((2 * h + 8, w + 8), np.uint8)
        cv2.putText(ink, s, (3, h + 3), 0, size, 255, 2, cv2.LINE_AA)
        ys, xs = slice(y - h - 3, y + h + 5), slice(x - 3, x + w + 5)
        truth[ys, xs][ink > 65] = kind
        cv2.putText(image, s, (x, y), 0, size, (24, 24, 24, 255), 2, cv2.LINE_AA)
        if kind > 1:
            xx, yy, ww, hh = cv2.boundingRect(ink)
            cv2.rectangle(expected, (x - 3 + xx, y - h - 3 + yy),
                          (x - 4 + xx + ww, y - h - 4 + yy + hh), 255, -1)

    if stress and phase == 0:
        text("My mail is", 60, 140)
        text("My phone no is", 60, 225)
        n = min(18, 1 + tick // 8, max(0, 120 - tick))
        text("orchid@example.org"[:n], 247, 140, 3)
        phone = "90000000012"[:min(11, 1 + tick // 2, (120 - tick) // 2)]
        text(phone, 305, 225, 3 if len(phone) < 10 else 2)
        text("WhatsApp:", 60, 330)
        text("9" if tick < 72 else "9000000001", 240, 330, 3 if tick < 72 else 2)
        text("9000000001" + ("7" if tick >= 30 else ""), 60, 425, 2)
        text("Price $42.90   18:25", 60, 535)
    elif phase == 0:
        text("Edit profile", 60, 70)
        text("E-mail ID:", 60, 160)
        text("Mobile no:", 60, 245)
        text("Save changes", 60, 335)
        for value, y, step in [("orchid@example.org", 160, 5), ("9000000001", 245, 2)]:
            n = min(len(value), tick // step + 1, (120 - tick) // 2)
            text(value[:n], 235, y, 3 if n < len(value) else 2)
        text("Order 1472   Total $42.90   18:25", 65, 500)
    elif phase == 1:
        cv2.rectangle(image, (320, 70), (950, 630), (244, 244, 244, 255), -1)
        text("Contact details", 400, 165)
        text("Phone: +1 202 555 0147", 381, 280, 2, 1.05)
        text("Online today", 400, 335)
        text("demo@example.org", 400, 425, 2, 1.08)
        text("Last active 12:04", 400, 490)
        # The label is public, independently of the value on the same line.
        truth[240:300, :485][truth[240:300, :485] == 2] = 1
        expected[240:300, :485] = 0
        if tick < 80:
            matrix = np.vstack([cv2.getRotationMatrix2D((640, 360), 14 if tick < 40 else -21, 0.92),
                                [0, 0, 1]])
        else:
            matrix = cv2.getPerspectiveTransform(np.float32([[320, 70], [950, 70], [950, 630], [320, 630]]),
                                                np.float32([[290, 175], [908, 55], [968, 555], [418, 685]]))
        matrix[0, 2] += 182 * np.sin(tick * 0.16) if stress else tick % 40
        image = cv2.warpPerspective(image, matrix, (1280, 720), borderValue=(35, 35, 35, 255))
        truth, expected = [cv2.warpPerspective(a, matrix, (1280, 720), flags=cv2.INTER_NEAREST)
                           for a in (truth, expected)]
        if stress and 47 <= tick < 60:
            image[180:355, 670:755] = (110, 110, 110, 255)
            truth[180:355, 670:755] = expected[180:355, 670:755] = 0
    else:
        for j in range(12):
            y = 54 + 51 * j - tick % 32
            text(f"12:{10 + j}  Chat {j + 1}", 24, y, size=0.62)
            text(["Thanks for joining", "Score 3 - 2", "Price $19.99", "2026-10-14"][j % 4],
                 230, y, size=0.69)
        if stress:
            text("Score 9000000001", 740, 84)
            text("FPS 120   Ping 18   XP +15000", 690, 335)
            text("Health 90%   Coins 340", 690, 470)
            if 40 <= tick < 43:
                text("flash@example.org", 690, 610, 2)
        else:
            text("Now playing", 740, 84)
        text("Email:", 695, 180)
        text("demo@example.org", 820, 180, 2)
        text("Watch again at 07:45", 730, 270)
        text("+1 202 555 0147", 710 + tick, 405, 2)
        text("This is an ordinary subtitle.", 690, 540)
    cv2.circle(image, (45 + i * 3, 704), 8, (160, 75, 60, 255), -1)
    return image, truth, expected


def scene(i):
    """Return native pixels and per-frame ground truth for private and public ink."""
    cut = (i // 120) % 2
    image = np.full((720, 1280, 4), 32 if cut else 248, np.uint8)
    image[:, :, 3] = 255
    truth = np.zeros(image.shape[:2], np.uint8)
    color = (245, 245, 245, 255) if cut else (12, 12, 12, 255)

    def text(value, x, y, kind=1, scale=0.75):
        cv2.putText(image, value, (x, y), 0, scale, color, 2, cv2.LINE_AA)
        # Never anti-alias class IDs: interpolating 2 against 0 creates false 1s.
        w, h = cv2.getTextSize(value, 0, scale, 2)[0]
        ink = np.zeros((2 * h + 8, w + 8), np.uint8)
        cv2.putText(ink, value, (3, h + 3), 0, scale, 255, 2, cv2.LINE_AA)
        patch = truth[y - h - 3:y + h + 5, x - 3:x + w + 5]
        patch[ink[:patch.shape[0], :patch.shape[1]] > 0] = kind

    text("Home    Library    Subscriptions", 22, 38)
    text("Search videos", 540, 38)
    text("demo@example.org", 960, 38, 2, 0.68)
    # Moving shapes, pan and a hard cut. Leave the side panel for scrolling text.
    image[70:540, :840] = (30, 46, 85, 255) if cut else (215, 175, 132, 255)
    for j in range(7):
        cv2.circle(image, (65 + (i * 5 + j * 100) % 700, 155 + 32 * j), 51,
                   (50 + j * 22, 180, 50 + j * 15, 255), -1)
    text("Now playing", 28, 590)
    text("Channel updates", 28, 650, scale=0.62)
    text("Discussion", 875, 110)
    y = 185 + (i * 2) % 220
    text("New messages", 882, y, scale=0.64)
    text("user@example.org", 882, y + 48, 2, 0.73)
    text("Thanks for sharing", 882, y + 96, scale=0.64)
    x = 370 + abs(i % 100 - 50) * 3
    text("+1 202 555 0147", x, 610, 2, 0.96)
    text("Play next", 900, 640)
    if 17 <= i % 90 < 20:
        text("flash@example.org", 420, 690, 3)
    return image, truth
