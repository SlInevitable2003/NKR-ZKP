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
                 monitor_backend: str | None = None):
        self.protocol = protocol
        self.circuit = circuit
        self.backend = backend
        self.cmds = cmds
        self.checks = checks
        self.density = density
        self.scale = scale
        self.monitor_backend = monitor_backend
        self.times: dict[str, float] = {}
        self.ts: dict[str, float] = {}
        self.prove_ms: float | None = None
        self.wall_ms: float | None = None
        self.throughput: float | None = None
        self.util_peak: float | None = None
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
                    self.util_peak = monitor.stop()["peak_util"]
                    monitor = None
                self.times[stage] = (t1 - t0) * 1000
                output += r.stdout + r.stderr
                if stage == "prove":
                    self.ts["prove_start"] = t0
                    self.wall_ms = self.times[stage]
                if r.returncode != 0:
                    print(f"$ {cmd}\n{r.stdout}{r.stderr}")
                    print(f"[run] {self}  命令失败, 退出码 {r.returncode}\n", flush=True)
                    return self.result()
        finally:
            if monitor is not None:
                monitor.stop()

        self.ts.setdefault("verify_end", time.perf_counter())
        self.ok = all(re.search(pat, output) for _, pat in self.checks)
        m = PROFILE_RE.search(output) or STARK_PROVE_RE.search(output)
        self.prove_ms = float(m.group(1)) if m else self.wall_ms
        if self.prove_ms:
            self.throughput = 1000.0 / self.prove_ms
        print(f"[run] {self}  prove {(self.prove_ms or 0):.1f} ms  "
              f"wall {(self.wall_ms or 0):.1f} ms  {'通过' if self.ok else '失败'}", flush=True)
        if not self.ok:
            print(output)
        return self.result()

    def result(self) -> dict:
        return {
            "protocol": self.protocol,
            "circuit": self.circuit,
            "backend": self.backend,
            "density": self.density,
            "scale": self.scale,
            "ok": self.ok,
            "prove_ms": self.prove_ms,
            "wall_ms": self.wall_ms,
            "throughput": self.throughput,
            "util_peak": self.util_peak,
            "ts": self.ts,
        }
