import re
import subprocess
import time

from test_script.monitor import DeviceMonitor

PROFILE_RE = re.compile(r"\[profile\]\s+\S*prove\.total\s*=\s*([\d.]+)\s*ms")
STARK_PROVE_RE = re.compile(r"Proof generated in\s+([\d.]+)\s*ms")


class TestCase:
    protocol: str
    circuit: str
    backend: str

    def __init__(self, protocol: str, circuit: str, backend: str,
                 cmds: list[tuple[str, str]], checks: list[tuple[str, str]],
                 density: str | None = None, scale: int | None = None,
                 monitor_backend: str | None = None, cards: int = 1,
                 nodes: int = 1, units: int = 1):
        self.protocol = protocol
        self.circuit = circuit
        self.backend = backend
        self.cmds = cmds
        self.checks = checks
        self.density = density
        self.scale = scale
        self.monitor_backend = monitor_backend
        self.cards = cards
        self.nodes = nodes
        self.units = units
        self.times: dict[str, float] = {}
        self.ts: dict[str, float] = {}
        self.prove_ms: float | None = None
        self.unit_ms: float | None = None
        self.cpu_ms: float | None = None
        self.wall_ms: float | None = None
        self.util_avg_90: float | None = None
        self.ok = False

    def __str__(self) -> str:
        parts = [self.protocol, self.circuit, self.backend]
        if self.density is not None:
            parts.append(self.density)
        if self.scale is not None:
            parts.append(f"2^{self.scale}")
        return "/".join(parts)

    def run(self) -> dict:
        output = ""
        monitor: DeviceMonitor | None = None
        util_samples: list[float] = []
        prove_times: list[float] = []
        try:
            for cmd, stage in self.cmds:
                if stage == "prove" and self.monitor_backend:
                    monitor = DeviceMonitor(self.monitor_backend)
                    monitor.start()
                t0 = time.perf_counter()
                r = subprocess.run(cmd, shell=True, text=True, encoding="utf-8",
                                   errors="replace", capture_output=True)
                t1 = time.perf_counter()
                if monitor is not None:
                    util_samples += monitor.stop()["samples"]
                    monitor = None
                self.times[stage] = (t1 - t0) * 1000
                output += r.stdout + r.stderr
                if stage == "prove":
                    self.ts["prove_start"] = t0
                    self.wall_ms = (self.wall_ms or 0.0) + self.times[stage]
                    prove_times.append(self._prove_ms(r.stdout + r.stderr, self.times[stage]))
                elif stage == "prove_cpu":
                    self.ts.setdefault("prove_start", t0)
                    self.cpu_ms = (self.cpu_ms or 0.0) + self._prove_ms(r.stdout + r.stderr, self.times[stage])
                if r.returncode != 0:
                    print(f"$ {cmd}\n{r.stdout}{r.stderr}")
                    print(f"[run] {self}  命令失败, 退出码 {r.returncode}\n", flush=True)
                    return self.result()
        finally:
            if monitor is not None:
                monitor.stop()

        self.ts.setdefault("verify_end", time.perf_counter())
        self.ok = all(re.search(pat, output) for _, pat in self.checks)
        if prove_times:
            if self.units > 1:
                # 指标 3：每个单元跑 nodes*cards 次，单元延迟取其中最大值；
                # 单元重复 units 次，总耗时取各单元延迟之和（吞吐再按卡数折算）。
                per = len(prove_times) // self.units
                unit_times = [max(prove_times[i * per:(i + 1) * per])
                              for i in range(self.units)]
                self.unit_ms = max(unit_times)
                self.prove_ms = sum(unit_times)
            elif self.cards > 1:
                per = len(prove_times) // self.cards
                self.prove_ms = max(sum(prove_times[i * per:(i + 1) * per]) for i in range(self.cards))
            else:
                self.prove_ms = sum(prove_times)
        high = [s for s in util_samples if s >= 90.0]
        self.util_avg_90 = sum(high) / len(high) if high else None
        if self.units > 1:
            print(f"[run] {self}  单元 {(self.unit_ms or 0):.1f} ms  "
                  f"总计 {(self.prove_ms or 0) / 1000:.2f} s  "
                  f"{'通过' if self.ok else '失败'}", flush=True)
        elif self.scale is not None:
            cpu = f"{self.cpu_ms:.1f}" if self.cpu_ms is not None else "-"
            print(f"[run] {self}  cpu {cpu} ms  "
                  f"{self.backend} {(self.prove_ms or 0):.1f} ms  "
                  f"{'通过' if self.ok else '失败'}", flush=True)
        else:
            print(f"[run] {self}  prove {(self.prove_ms or 0):.1f} ms  "
                  f"wall {(self.wall_ms or 0):.1f} ms  "
                  f"{'通过' if self.ok else '失败'}", flush=True)
        if not self.ok:
            print(output)
        return self.result()

    def _prove_ms(self, text: str, wall_ms: float) -> float:
        values = [float(x) for x in PROFILE_RE.findall(text)]
        if values:
            return sum(values)
        match = STARK_PROVE_RE.search(text)
        if match:
            return float(match.group(1))
        return wall_ms

    def result(self) -> dict:
        return {
            "protocol": self.protocol,
            "circuit": self.circuit,
            "backend": self.backend,
            "density": self.density,
            "scale": self.scale,
            "ok": self.ok,
            "prove_ms": self.prove_ms,
            "unit_ms": self.unit_ms,
            "cpu_ms": self.cpu_ms,
            "wall_ms": self.wall_ms,
            "util_avg_90": self.util_avg_90,
            "cards": self.cards,
            "nodes": self.nodes,
            "units": self.units,
            "ts": self.ts,
        }
