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
CIRCUIT_LABELS_2_2 = {
    "matmul": "MatMul",
    "fibonacci": "Fibonacci",
    "poseidon": "Poseidon",
    "sql": "SQL",
}
DENSITY_LABELS = {"full": "full", "hybrid": "hybrid", "sparse": "sparse"}
CIRCUIT_ORDER = ["matmul", "fibonacci", "poseidon", "sql"]
DENSITY_ORDER = ["full", "hybrid", "sparse"]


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

    def write_md_2_2(self, path: Path):
        """指标 2.2 报告：吞吐（Proof/s）+ 加速比 + 计算单元利用率峰值。"""
        path.parent.mkdir(parents=True, exist_ok=True)
        accel = "cuda" if any(r["backend"] == "cuda" for r in self.rows) else "hip"
        accel_label = BACKENDS[accel]
        lines = [
            f"# 2.2 单卡性能与资源利用率测试（{HOSTS.get(self.host, self.host)} 机器）",
            "",
            f"电路：Groth16 全电路 × 全密度　规模：2^20 ~ 2^26　后端：CPU、{accel_label}",
            "",
            f"| 电路 | 密度 | 规模 | CPU 吞吐 (Proof/s) | {accel_label} 吞吐 (Proof/s) | 加速比 | 计算单元利用率峰值 (%) | 验证结果 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        pairs: dict[tuple, dict] = {}
        for r in self.rows:
            pairs.setdefault((r["circuit"], r["density"], r["scale"]), {})[r["backend"]] = r

        def key(item):
            circuit, density, scale = item[0]
            return (CIRCUIT_ORDER.index(circuit),
                    DENSITY_ORDER.index(density if density in DENSITY_ORDER else "full"),
                    scale)

        for (circuit, density, scale), by_backend in sorted(pairs.items(), key=key):
            cpu = by_backend.get("cpu")
            acc = by_backend.get(accel)
            cpu_tp = cpu["throughput"] if cpu else None
            acc_tp = acc["throughput"] if acc else None
            speedup = acc_tp / cpu_tp if (acc_tp and cpu_tp) else None
            util = acc["util_peak"] if acc else None
            ok = bool(cpu and cpu["ok"]) and (acc is None or acc["ok"])
            lines.append(
                f"| {CIRCUIT_LABELS_2_2.get(circuit, circuit)} | "
                f"{DENSITY_LABELS.get(density, density)} | 2^{scale} | "
                f"{self._rate(cpu_tp)} | {self._rate(acc_tp)} | {self._speedup(speedup)} | "
                f"{self._pct(util)} | {'通过' if ok else '失败'} |"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    @staticmethod
    def _ms(value):
        return f"{value:.1f}" if value is not None else "-"

    @staticmethod
    def _speedup(value):
        return f"{value:.1f}x" if value else "-"

    @staticmethod
    def _pct(value):
        return f"{value:.1f}" if value is not None else "-"

    @staticmethod
    def _rate(value):
        if value is None:
            return "-"
        if value >= 100:
            return f"{value:.1f}"
        if value >= 1:
            return f"{value:.3f}"
        if value >= 0.001:
            return f"{value:.5f}"
        return f"{value:.2e}"
