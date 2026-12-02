"""单卡计算单元利用率采样器（指标 2.2 用）。

在被测 prove 进程运行期间，用一个常驻子进程轮询 ``nvidia-smi``（CUDA）或
``rocm-smi``（HIP/DCU），记录计算单元（SM）利用率，最后取峰值。

按需求只测计算单元占用率，不测显存带宽/显存容量；只报峰值。

设备选择交给运行环境：跟随 ``CUDA_VISIBLE_DEVICES`` / ``ROCR_VISIBLE_DEVICES``
（例如 SLURM ``--gpus=1`` 会通过该变量分配具体卡），不硬编码卡号。
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# DCU 的查询命令与字段名在 BW1000 / ROCm 6.3 上可能因驱动版本不同而需微调；
# 若目标机只有 amd-smi，把 _hip_query 里的命令替换成对应写法即可，其余不变。
_CUDA_CMD = ["nvidia-smi", "-i", "{device}",
             "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
_HIP_CMD = ["rocm-smi", "-d", "{device}", "--showuse", "--csv"]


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
        # 表头行形如 "device,GPU use (%)"，按首列 "device" 跳过
        if "device" in fields[0].lower():
            continue
        # 数据行形如 "card0, 92"，跳过设备标识列，取第一个数字字段
        for field in fields[1:]:
            value = _parse_float(field)
            if value is not None:
                return value
    return None


QUERIES = {"cuda": _cuda_query, "hip": _hip_query}


def sample_loop(backend: str, interval_ms: float) -> None:
    device = _device_index(backend)
    query = QUERIES[backend]
    period = interval_ms / 1000.0
    while True:
        value = query(device)
        print("NA" if value is None else f"{value:.1f}", flush=True)
        time.sleep(period)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="device utilization sampler")
    parser.add_argument("--backend", required=True, choices=["cuda", "hip"])
    parser.add_argument("--interval-ms", type=float, default=100.0)
    args = parser.parse_args(argv)

    tool = "nvidia-smi" if args.backend == "cuda" else "rocm-smi"
    if shutil.which(tool) is None:
        print("NA", flush=True)
        return 2
    sample_loop(args.backend, args.interval_ms)
    return 0


class DeviceMonitor:
    """在被测命令前后启动/停止采样子进程，返回峰值计算单元利用率。"""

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
            return {"peak_util": None}
        proc, self.proc = self.proc, None
        proc.terminate()
        try:
            out, _ = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
        values = []
        for token in out.split():
            value = _parse_float(token)
            if value is not None:
                values.append(value)
        return {"peak_util": max(values) if values else None}


if __name__ == "__main__":
    raise SystemExit(main())
