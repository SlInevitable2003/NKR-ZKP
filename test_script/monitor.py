"""单卡设备利用率采样器（指标 2.2 / 2.3 / 3 用）。

在被测 prove 进程运行期间，用一个常驻子进程轮询 ``nvidia-smi``（CUDA）或
``rocm-smi``（HIP/DCU），在后台累计 10 组统计量：利用率 >= 0% / 10% / ... /
90% 的采样点各自的均值与采样数。子进程退出时一次性上报这 10 组数据，
调用方取其中「仍大于 90% 的最小均值」作为报告值（比只看 >=90% 的均值更保守，
不会被少量 100% 采样点拉高）。

按需求只测设备占用率，不测显存带宽/显存容量。

设备选择交给运行环境：跟随 ``CUDA_VISIBLE_DEVICES`` / ``ROCR_VISIBLE_DEVICES``
（例如 SLURM ``--gpus=1`` 会通过该变量分配具体卡），不硬编码卡号。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

_CUDA_CMD = ["nvidia-smi", "-i", "{device}",
             "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
_HIP_CMD = ["rocm-smi", "-d", "{device}", "--showuse", "--csv"]

# 后台累计的 10 个阈值：0%, 10%, ..., 90%
THRESHOLDS = tuple(range(0, 100, 10))


def _device_index(backend: str) -> int:
    var = "CUDA_VISIBLE_DEVICES" if backend == "cuda" else "ROCR_VISIBLE_DEVICES"
    first = os.environ.get(var, "").split(",")[0].strip()
    return int(first) if first.isdigit() else 0


def _parse_float(token: str) -> float | None:
    token = token.strip().rstrip("%").strip()
    if not token:
        return None
    try:
        return float(token)
    except ValueError:
        return None


def _cuda_query(device: int) -> float | None:
    cmd = [part.format(device=device) for part in _CUDA_CMD]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    return _parse_float(proc.stdout.strip().split()[0])


def _hip_query(device: int) -> float | None:
    cmd = [part.format(device=device) for part in _HIP_CMD]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    for line in proc.stdout.strip().splitlines():
        fields = [field.strip() for field in line.split(",")]
        if not fields:
            continue
        # BW1000: 表头 "device,HCU use (%)"，数据行 "card0,<值>"
        if "device" in fields[0].lower():
            continue
        for field in fields[1:]:
            value = _parse_float(field)
            if value is not None:
                return value
    return None


QUERIES = {"cuda": _cuda_query, "hip": _hip_query}


def threshold_avg_above_90(totals: dict[int, tuple[float, int]]) -> float | None:
    """从各阈值累计量里取「仍 >90% 的最小均值」。

    totals 形如 {阈值: (采样值之和, 采样数)}。均值为空或没有一个阈值均值
    超过 90% 时返回 None。
    """
    averages = []
    for threshold, (total, count) in totals.items():
        if count <= 0:
            continue
        average = total / count
        if average > 90.0:
            averages.append(average)
    return min(averages) if averages else None


class _Sampler:
    """后台采样循环：维护 10 组阈值累计量，收到 SIGTERM 时上报后退出。"""

    def __init__(self, backend: str, interval_ms: float):
        self.backend = backend
        self.interval_ms = interval_ms
        self.stop_requested = False
        self.sums = [0.0] * len(THRESHOLDS)
        self.counts = [0] * len(THRESHOLDS)

    def request_stop(self, signum: int, frame) -> None:
        self.stop_requested = True

    def record(self, value: float) -> None:
        for index, threshold in enumerate(THRESHOLDS):
            if value >= threshold:
                self.sums[index] += value
                self.counts[index] += 1

    def report(self) -> None:
        payload = [[threshold, round(self.sums[index], 3), self.counts[index]]
                   for index, threshold in enumerate(THRESHOLDS)]
        print(json.dumps({"thresholds": payload}), flush=True)

    def run(self) -> None:
        device = _device_index(self.backend)
        query = QUERIES[self.backend]
        period = self.interval_ms / 1000.0
        while not self.stop_requested:
            value = query(device)
            if value is not None:
                self.record(value)
            time.sleep(period)
        self.report()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="device utilization sampler")
    parser.add_argument("--backend", required=True, choices=["cuda", "hip"])
    parser.add_argument("--interval-ms", type=float, default=100.0)
    args = parser.parse_args(argv)

    tool = "nvidia-smi" if args.backend == "cuda" else "rocm-smi"
    if shutil.which(tool) is None:
        print("NA", flush=True)
        return 2

    sampler = _Sampler(args.backend, args.interval_ms)
    # 由父进程 terminate() 触发上报，避免采样数据留在管道里。
    signal.signal(signal.SIGTERM, sampler.request_stop)
    signal.signal(signal.SIGINT, sampler.request_stop)
    sampler.run()
    return 0


def _parse_report(text: str) -> dict[int, tuple[float, int]]:
    """解析子进程最后一行 JSON 上报，返回 {阈值: (和, 采样数)}。"""
    for line in reversed(text.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        totals: dict[int, tuple[float, int]] = {}
        for item in payload.get("thresholds", []):
            if len(item) != 3:
                continue
            threshold, total, count = item
            totals[int(threshold)] = (float(total), int(count))
        return totals
    return {}


class DeviceMonitor:
    """在被测命令前后启动/停止采样子进程，stop() 返回各阈值累计量。"""

    def __init__(self, backend: str, interval_ms: float = 100.0):
        self.backend = backend
        self.interval_ms = interval_ms
        self.proc: subprocess.Popen | None = None

    def start(self) -> None:
        worker = Path(__file__).resolve()
        self.proc = subprocess.Popen(
            [sys.executable, str(worker),
             "--backend", self.backend,
             "--interval-ms", str(self.interval_ms)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

    def stop(self) -> dict:
        if self.proc is None:
            return {"thresholds": {}}
        proc, self.proc = self.proc, None
        proc.terminate()
        try:
            out, _ = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
        return {"thresholds": _parse_report(out or "")}


if __name__ == "__main__":
    raise SystemExit(main())
