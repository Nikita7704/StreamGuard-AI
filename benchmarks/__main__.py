"""Run a synthetic check or replay via python -m benchmarks."""

import argparse
import os
from time import perf_counter, process_time, sleep

import cv2
import numpy as np

from benchmarks import SAMPLES, fixture, report_gpu, scenario, scene, start_gpu_monitor, working_set
from streamguard.ocr import Worker, engine, scan
from streamguard.preview import render, unique
from streamguard.privacy import CATEGORIES, censor

OPTIONS = (0.5, ["Project Orchid"], CATEGORIES)


def check_labels(model):
    image = np.full((400, 1100, 4), 255, np.uint8)
    labels = ["Email: ", "Contact: ", "Card: "]
    for j, label in enumerate(labels):
        cv2.putText(image, label + SAMPLES[j][1], (20, 85 + 90 * j), 0, 1.35,
                    (0, 0, 0, 255), 2, cv2.LINE_AA)
    boxes, _ = scan(model, image, 0.5, [], CATEGORIES)
    masked = censor(image, boxes, [], 6)
    for j, label in enumerate(labels):
        y = 85 + 90 * j
        width = cv2.getTextSize(label, 0, 1.35, 2)[0][0]
        region = masked[y - 35:y + 15, 20 + width - 3:, 0]
        ink = image[y - 35:y + 15, 20 + width - 3:, 0] < 255
        kept = np.array_equal(image[y - 35:y + 15, :width - 10], masked[y - 35:y + 15, :width - 10])
        print(label, "label body preserved", kept, "value covered", not region[ink].any())


def check() -> None:
    model = engine()
    print("Provider", model.provider)
    image = fixture()
    times = []
    for _ in range(3):
        boxes, ms = scan(model, image, *OPTIONS)
        times.append(ms)
    print(f"Mean OCR time over three scans: {np.mean(times):.1f} ms")
    for index, (label, _) in enumerate(SAMPLES):
        hit = any(top <= 45 + index * 75 <= bottom for _, top, _, bottom in boxes)
        print(label, "masked" if hit else "clear")
    check_labels(model)


def ocr_scene(i):
    image = np.roll(fixture(), (i // 15 % 2) * 32, axis=0)
    image[0, 0, 0] = i % 255
    return image


def leaks(image, i):
    shift = (i // 15 % 2) * 32
    return any(image[shift + 45 + j * 75, 65:280].any() for j in range(4))


def uncovered(image, sample):
    shift = ((sample.sequence - 1) // 15 % 2) * 32
    rows = slice(shift + 10, shift + 300)
    ink = sample.pixels[rows, :, 0] < 255
    return bool(image[rows][ink].any())


def measure(device):
    model = engine(device)
    print("Detection and recognition providers:",
          *(p.session.session.get_providers()[0] for p in (model.text_det, model.text_rec)))
    timings, stages = [], []
    healthy = 0
    for i in range(6):
        boxes, ms = scan(model, ocr_scene(i * 15), *OPTIONS)
        timings.append(ms)
        stages.append(model.profile)
        shift = i % 2 * 32
        for row in range(5):
            hit = any(y <= shift + 45 + row * 75 <= bottom for x, y, right, bottom in boxes)
            healthy += int(hit == (row < 4))
    print("6 calls mean/P95 ms", np.round([np.mean(timings), np.percentile(timings, 95)], 2),
          "correct row decisions", healthy, "/30")
    print("Mean prepare/detect/recognize/other ms", np.round(np.mean(stages, axis=0), 2))
    print("Warm mean ms", round(np.mean(timings[1:]), 2))


def replay_ocr(device, hz, delay):
    worker = Worker(hz, *OPTIONS, device, delay)
    monitor = None
    try:
        monitor = start_gpu_monitor()
        previous = None
        blocked = True
        transitions = exposed = partial = 0
        delays = []
        start, cpu = perf_counter(), process_time()
        for i in range(360):
            sleep(max(0, start + i / 30 - perf_counter()))
            image = ocr_scene(i)
            worker.submit(image)
            sample, _ = worker.output(perf_counter())
            if worker.failed:
                raise RuntimeError("OCR failed during replay")
            transitions += int(sample is None and not blocked)
            blocked = sample is None
            if sample and sample is not previous:
                output = render(sample.pixels, "native", "", sample.boxes, [], 6)
                delays.append(perf_counter() - sample.captured)
                exposed += int(leaks(output, sample.sequence - 1))
                partial += int(uncovered(output, sample))
            previous = sample
        seconds = perf_counter() - start
        print("Process CPU % of logical capacity",
              round(100 * (process_time() - cpu) / seconds / os.cpu_count(), 2))
        print("Scans/s, new preview FPS, mean release delay s",
              np.round([worker.scans / seconds, len(delays) / seconds, np.mean(delays) if delays else np.nan], 3))
        print("Exposed probes / releases, black transitions", exposed, len(delays), transitions)
        print("Releases with any uncovered sensitive ink", partial)
    finally:
        report_gpu(monitor, "Device-wide peak MiB / mean GPU %")
        worker.close()


def replay_privacy(mode, device, stress=False):
    worker = Worker(6, 0.5, [], CATEGORIES, device, 2, mode)
    monitor = None
    try:
        deadline = perf_counter() + 60
        while worker.provider == "loading":
            if worker.failed or perf_counter() > deadline:
                raise RuntimeError("Cannot initialize OCR")
            sleep(0.01)
        monitor = start_gpu_monitor()
        last = previous = None
        counts = np.zeros((3, 6), int)
        latencies, delays, excess, polls = [], [], [], []
        count = seen = peak = 0
        start, cpu = perf_counter(), process_time()
        while perf_counter() - start < 14.25:
            if count < 360 and perf_counter() - start >= count / 30:
                image = scenario(count, stress)[0]
                worker.submit(image)
                count += 1
                peak = max(peak, working_set())
            now = perf_counter()
            sample, _ = worker.output(now)
            polls.append((perf_counter() - now) * 1000)
            if worker.failed:
                raise RuntimeError("OCR failed")
            if worker.scans != seen:
                seen = worker.scans
                latencies.append(worker.result[2])
            if sample is None or sample is previous:
                sleep(0.002)
                continue
            previous = sample
            out = render(sample.pixels, "native", "", sample.boxes, [], 6)
            if not unique(out, last):
                continue
            last = out
            delays.append(perf_counter() - sample.captured)
            index = sample.sequence - 1
            _, truth, expected = scenario(index, stress)
            visible = out[:, :, 0] != 0
            counts[index // 120] += [1, np.any(truth >= 2), np.any(visible & (truth >= 2)),
                                  np.any(truth == 3), np.any(visible & (truth == 3)),
                                  np.any(~visible & (truth == 1))]
            excess.append(np.mean(~visible & (expected == 0)) * 100)
        print(mode, "released/private/exposed/partial/exposed partial/public hit", counts.tolist(),
              counts.sum(axis=0).tolist())
        print("fps, avg/P95 OCR, excess %, delay s, CPU %, RAM MiB, P95 poll ms",
              np.round([len(delays) / 12, np.mean(latencies), np.percentile(latencies, 95),
                        np.mean(excess), np.mean(delays), (process_time() - cpu) * 100 /
                        (perf_counter() - start) / os.cpu_count(), peak, np.percentile(polls, 95)], 3))
    finally:
        report_gpu(monitor, "peak GPU MiB / mean GPU %")
        worker.close()


def profile_privacy(device):
    model = engine(device)
    stages = []
    scan(model, scenario(240)[0], 0.5, [], CATEGORIES)
    for i in range(241, 301, 5):
        _, ms = scan(model, scenario(i)[0], 0.5, [], CATEGORIES)
        stages.append([*model.profile, ms, model.text_rec.hits])
    print("prepare/detect/recognize/other/total ms and cache hits", np.round(np.mean(stages, axis=0), 2))


def profile_video(device):
    frames = [scene(i)[0] for i in range(0, 100, 10)]
    for side, batch, cache in [(1280, 6, False), (960, 6, False), (1280, 12, False), (1280, 6, True)]:
        model = engine(device, side, cache)
        if not cache:
            model.text_rec.rec_batch_num = batch
        scan(model, frames[0], 0.5, [], CATEGORIES)
        times, stages, hits = [], [], 0
        for a in frames:
            boxes, ms = scan(model, a, 0.5, [], CATEGORIES)
            times.append(ms)
            stages.append(model.profile)
            hits += any(x < 1020 and y < 30 < b and r > 1020 for x, y, r, b in boxes)
        print(side, batch, "cache", cache, "avg/P95", np.round([np.mean(times), np.percentile(times, 95)], 2),
              "prep/det/rec/other", np.round(np.mean(stages, axis=0), 2), "small hits", hits)


def replay_video(mode, device, hz, side):
    worker = Worker(hz, 0.5, [], CATEGORIES, device, 2, mode, side=side)
    monitor = None
    try:
        # Model import can stall this synthetic producer. Start its clock only
        # once both sessions exist, still including the first inference.
        deadline = perf_counter() + 60
        while worker.provider == "loading":
            if worker.failed or perf_counter() > deadline:
                raise RuntimeError("OCR initialization failed")
            sleep(0.01)
        monitor = start_gpu_monitor()
        previous = last_image = None
        latencies, delays, costs, output_times = [], [], [], []
        count = wrong = exposed = flash = missed = seen = 0
        tracked = exposed_tracked = transitions = active_scans = 0
        last_exposure = None
        freeze_start = None
        frozen = 0.0
        released_slots = set()
        peak = 0
        start, cpu = perf_counter(), process_time()
        while True:
            now = perf_counter()
            elapsed = now - start
            if elapsed >= 12.2:
                break
            if count < 300 and elapsed >= count / 30:
                frame, _ = scene(count)
                worker.submit(frame, perf_counter())
                count += 1
                peak = max(peak, working_set())
            before = perf_counter()
            sample, status = worker.output(before)
            if status.startswith("FROZEN"):
                if freeze_start is None:
                    freeze_start = before
            elif freeze_start is not None:
                frozen += before - freeze_start
                freeze_start = None
            if worker.failed:
                raise RuntimeError("OCR failed")
            costs.append((perf_counter() - before) * 1000)
            if worker.scans != seen:
                seen = worker.scans
                if before - start < 10:
                    active_scans = seen
                latencies.append(worker.result[2])
            if sample is not None and sample is not previous:
                previous = sample
                out = render(sample.pixels, "native", "", sample.boxes, [], 6)
                if not unique(out, last_image):
                    continue
                last_image = out
                output_times.append(perf_counter())
                slot = int((output_times[-1] - start - 2) * 30)
                if 0 <= slot < 300:
                    released_slots.add(slot)
                delays.append(output_times[-1] - sample.captured)
                _, labels = scene(sample.sequence - 1)
                visible = out[:, :, 0] != 0
                leak = bool(np.any(visible & (labels >= 2)))
                exposed += leak
                tracked += bool(sample.tracked)
                exposed_tracked += bool(sample.tracked) and leak
                transitions += last_exposure is not None and leak != last_exposure
                last_exposure = leak
                wrong += int(np.any(~visible & (labels == 1)))
                flash += int(np.any(labels == 3))
                missed += int(np.any(visible & (labels == 3)))
            else:
                sleep(0.002)
        if not delays:
            raise RuntimeError("No releases during replay")
        print(mode, "synthetic input FPS / unique output FPS / scans per input second",
              count / 10, round(len(delays) / max(10, output_times[-1] - start - 2), 2),
              active_scans / 10)
        print("latency avg/p95 ms, mean delay s, polling avg/p95 ms",
              np.round([np.mean(latencies), np.percentile(latencies, 95), np.mean(delays),
                        np.mean(costs), np.percentile(costs, 95)], 3))
        print("unique, exposed, overmasked, flash shown, flash exposed",
              len(delays), exposed, wrong, flash, missed)
        if freeze_start is not None:
            frozen += perf_counter() - freeze_start
        print("unreleased inputs, empty 30 Hz slots, flagged freeze seconds, tracked releases,"
              " exposed tracked, exposure transitions", count - len(delays),
              300 - len(released_slots), round(frozen, 3), tracked, exposed_tracked, transitions)
        print("process CPU % / peak working set MiB",
              round((process_time() - cpu) * 100/(perf_counter() - start) / os.cpu_count(), 2), round(peak))
    finally:
        report_gpu(monitor, "device peak MiB / mean GPU %")
        worker.close()


def main():
    parser = argparse.ArgumentParser(prog="python -m benchmarks", description=__doc__)
    commands = parser.add_subparsers(dest="task", required=True)
    commands.add_parser("check", help="Check fictional OCR rows and adjacent labels")
    ocr = commands.add_parser("ocr", help="Measure OCR and scrolling playback")
    privacy = commands.add_parser("privacy", help="Replay typing, edits and motion")
    video = commands.add_parser("video", help="Replay synthetic browser video")

    ocr.add_argument("--device", choices=("cpu", "cuda"), required=True)
    ocr.add_argument("--ocr-hz", type=int, choices=range(1, 31), default=3)
    for replay in (privacy, video):
        replay.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        replay.add_argument("--mode", choices=("strict", "smooth", "profile"), required=True)
    privacy.add_argument("--stress", action="store_true")
    video.add_argument("--ocr-hz", type=int, choices=range(1, 31), default=6)
    video.add_argument("--ocr-side", type=int, default=1280)
    args = parser.parse_args()

    if args.task == "check":
        check()
    elif args.task == "ocr":
        measure(args.device)
        replay_ocr(args.device, args.ocr_hz, 2)
    elif args.task == "privacy":
        if args.mode == "profile":
            profile_privacy(args.device)
        else:
            replay_privacy(args.mode, args.device, args.stress)
    elif args.mode == "profile":
        profile_video(args.device)
    else:
        replay_video(args.mode, args.device, args.ocr_hz, args.ocr_side)


if __name__ == "__main__":
    main()
