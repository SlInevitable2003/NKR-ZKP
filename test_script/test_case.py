import re
import subprocess
import time

PROFILE_RE = re.compile(r"\[profile\]\s+\S*prove\.total\s*=\s*([\d.]+)\s*ms")
STARK_PROVE_RE = re.compile(r"Proof generated in\s+([\d.]+)\s*ms")


class TestCase:
    protocol: str
    circuit: str
    backend: str

    def __init__(self, protocol: str, circuit: str, backend: str,
                 cmds: list[tuple[str, str]], checks: list[tuple[str, str]]):
        self.protocol = protocol
        self.circuit = circuit
        self.backend = backend
        self.cmds = cmds
        self.checks = checks
        self.times: dict[str, float] = {}
        self.ts: dict[str, float] = {}
        self.prove_ms: float | None = None
        self.wall_ms: float | None = None
        self.ok = False

    def __str__(self) -> str:
        return f"{self.protocol}/{self.circuit}/{self.backend}"

    def run(self) -> dict:
        output = ""
        for cmd, stage in self.cmds:
            t0 = time.perf_counter()
            r = subprocess.run(cmd, shell=True, text=True, encoding="utf-8",
                               errors="replace", capture_output=True)
            t1 = time.perf_counter()
            self.times[stage] = (t1 - t0) * 1000
            output += r.stdout + r.stderr
            if stage == "prove":
                self.ts["prove_start"] = t0
                self.wall_ms = self.times[stage]
            if r.returncode != 0:
                print(f"$ {cmd}\n{r.stdout}{r.stderr}")
                print(f"[run] {self}  命令失败, 退出码 {r.returncode}\n", flush=True)
                return self.result()
        self.ts.setdefault("verify_end", time.perf_counter())
        self.ok = all(re.search(pat, output) for _, pat in self.checks)
        m = PROFILE_RE.search(output) or STARK_PROVE_RE.search(output)
        self.prove_ms = float(m.group(1)) if m else self.wall_ms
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
            "ok": self.ok,
            "prove_ms": self.prove_ms,
            "wall_ms": self.wall_ms,
            "ts": self.ts,
        }
