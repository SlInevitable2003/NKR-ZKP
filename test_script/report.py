from pathlib import Path

HOSTS = {"gpu": "GPU", "dcu": "DCU", "cpu": "CPU"}
BACKENDS = {"cpu": "CPU", "cuda": "GPU", "hip": "DCU"}
PROTOCOLS = {"groth16": "Groth16", "plonk": "PLONK", "stark": "zkSTARK"}
CIRCUIT_LABELS = {
    "matmul": "MATMULT-20",
    "fibonacci": "FIBONACCI-20",
    "poseidon": "POSEIDON-20",
    "sql": "SQL-20",
}


class Report:
    def __init__(self, host: str):
        self.host = host
        self.rows: list[dict] = []
        self.switches: list[dict] = []

    def add(self, result: dict) -> dict | None:
        switch = None
        if self.rows and self.rows[-1]["protocol"] != result["protocol"]:
            prev = self.rows[-1]
            start = result["ts"].get("prove_start")
            end = prev["ts"].get("verify_end")
            if start is not None and end is not None:
                switch = {"prev": prev["protocol"], "next": result["protocol"],
                          "ms": (start - end) * 1000}
                self.switches.append(switch)
        self.rows.append(result)
        return switch

    def write_md(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        accel = "cuda" if any(r["backend"] == "cuda" for r in self.rows) else "hip"
        accel_label = BACKENDS[accel]
        lines = [
            f"# 2.1 多协议支持测试（{HOSTS.get(self.host, self.host)} 机器）",
            "",
            f"规模：2^20　后端：CPU、{accel_label}",
            "",
            f"| 协议 | 电路 | CPU 证明生成 (ms) | {accel_label} 证明生成 (ms) | 加速比 | 验证结果 |",
            "| --- | --- | ---: | ---: | ---: | --- |",
        ]
        pairs: dict[tuple[str, str], dict[str, dict]] = {}
        for r in self.rows:
            pairs.setdefault((r["protocol"], r["circuit"]), {})[r["backend"]] = r
        for (protocol, circuit), by_backend in pairs.items():
            cpu = by_backend.get("cpu")
            acc = by_backend.get(accel)
            cpu_ms = cpu["prove_ms"] if cpu else None
            acc_ms = acc["prove_ms"] if acc else None
            speedup = cpu_ms / acc_ms if cpu_ms and acc_ms else None
            ok = bool(cpu and cpu["ok"]) and (acc is None or acc["ok"])
            lines.append(
                f"| {PROTOCOLS.get(protocol, protocol)} | {CIRCUIT_LABELS.get(circuit, circuit)} | "
                f"{self._ms(cpu_ms)} | {self._ms(acc_ms)} | {self._speedup(speedup)} | "
                f"{'通过' if ok else '失败'} |"
            )
        lines += ["", "## 协议切换", "", "| 切换 | 用时 (ms) |", "| --- | ---: |"]
        for s in self.switches:
            lines.append(
                f"| {PROTOCOLS.get(s['prev'], s['prev'])} → {PROTOCOLS.get(s['next'], s['next'])} "
                f"| {s['ms']:.3f} |"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    @staticmethod
    def _ms(value):
        return f"{value:.1f}" if value is not None else "-"

    @staticmethod
    def _speedup(value):
        return f"{value:.1f}x" if value else "-"
