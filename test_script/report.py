import json
from pathlib import Path

HOSTS = {"gpu": "GPU", "dcu": "DCU", "cpu": "CPU"}
BACKENDS = {"cuda": "GPU", "hip": "DCU"}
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
APP_LABELS = {"poseidon": "Blockchain", "sql": "vDatabase"}
CIRCUIT_ORDER = ["matmul", "fibonacci", "poseidon", "sql"]
DENSITY_ORDER = ["full", "hybrid", "sparse"]


def load_cpu_baselines(host: str) -> list[dict] | None:
    """读取 0 项生成的 CPU 基准结果。缺失时返回 None。

    纯 CPU 主机（85 系列 CPU）生成的结果缓存在 results/0/cpu.json；GPU/DCU
    机器上没有自己的基准时，回退使用该文件，使同一份 CPU 基线可被复用。
    """
    for name in (host, "cpu"):
        path = Path("results") / "0" / f"{name}.json"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
        return data.get("rows")
    return None


class Report:
    def __init__(self, host: str, cpu_baselines: list[dict] | None = None):
        self.host = host
        self.rows: list[dict] = []
        self.switches: list[dict] = []
        self.cpu_baselines = cpu_baselines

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

    def _cpu_2_1(self, protocol: str, circuit: str) -> dict | None:
        for row in self.cpu_baselines or []:
            if (row["protocol"] == protocol and row["circuit"] == circuit
                    and row["scale"] is None):
                return row
        return None

    def _cpu_2_2_ms(self, circuit: str, density: str, scale: int) -> float | None:
        rows = [
            row for row in self.cpu_baselines or []
            if row["protocol"] == "groth16" and row["scale"] is not None
            and row["circuit"] == circuit and row["density"] == density
        ]
        candidates = [row for row in rows if row["scale"] <= scale]
        if not candidates:
            return None
        base = max(candidates, key=lambda row: row["scale"])
        return base["prove_ms"] * (1 << (scale - base["scale"]))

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
        for r in self.rows:
            cpu = self._cpu_2_1(r["protocol"], r["circuit"])
            cpu_ms = cpu["prove_ms"] if cpu else None
            acc_ms = r["prove_ms"]
            speedup = cpu_ms / acc_ms if cpu_ms and acc_ms else None
            ok = r["ok"] and (cpu is None or cpu["ok"])
            lines.append(
                f"| {PROTOCOLS.get(r['protocol'], r['protocol'])} | "
                f"{CIRCUIT_LABELS.get(r['circuit'], r['circuit'])} | "
                f"{self._ms(cpu_ms)} | {self._ms(acc_ms)} | "
                f"{self._speedup(speedup)} | {'通过' if ok else '失败'} |"
            )
        lines += ["", "## 协议切换", "", "| 切换 | 用时 (ms) |", "| --- | ---: |"]
        for s in self.switches:
            lines.append(
                f"| {PROTOCOLS.get(s['prev'], s['prev'])} → {PROTOCOLS.get(s['next'], s['next'])} "
                f"| {s['ms']:.3f} |"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_md_2_2(self, path: Path):
        """指标 2.2 报告：吞吐（Proof/s）+ 加速比 + 设备利用率。"""
        path.parent.mkdir(parents=True, exist_ok=True)
        accel = "cuda" if any(r["backend"] == "cuda" for r in self.rows) else "hip"
        accel_label = BACKENDS[accel]
        lines = [
            f"# 2.2 单卡性能与资源利用率测试（{HOSTS.get(self.host, self.host)} 机器）",
            "",
            f"电路：Groth16 全电路 × 全密度　规模：2^20 ~ 2^26　后端：CPU、{accel_label}",
            "",
            f"| 电路 | 密度 | 规模 | CPU 吞吐 (Proof/s) | {accel_label} 吞吐 (Proof/s) | 加速比 | 设备利用率 | 证明生成 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        rows = sorted(
            self.rows,
            key=lambda r: (CIRCUIT_ORDER.index(r["circuit"]),
                           DENSITY_ORDER.index(r["density"]),
                           r["scale"]))
        for r in rows:
            cpu_ms = self._cpu_2_2_ms(r["circuit"], r["density"], r["scale"])
            cpu_tp = 1000.0 / cpu_ms if cpu_ms else None
            acc_tp = 1000.0 / r["prove_ms"] if r["prove_ms"] else None
            speedup = acc_tp / cpu_tp if (acc_tp and cpu_tp) else None
            lines.append(
                f"| {CIRCUIT_LABELS_2_2.get(r['circuit'], r['circuit'])} | "
                f"{DENSITY_LABELS.get(r['density'], r['density'])} | 2^{r['scale']} | "
                f"{self._rate(cpu_tp)} | {self._rate(acc_tp)} | {self._speedup(speedup)} | "
                f"{self._pct(r['util_avg_90'])} | {'通过' if r['ok'] else '失败'} |"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_md_2_3(self, path: Path):
        """指标 2.3 报告：4 卡吞吐 + 4 卡延迟 + 加速比 + 设备利用率。"""
        path.parent.mkdir(parents=True, exist_ok=True)
        accel = "cuda" if any(r["backend"] == "cuda" for r in self.rows) else "hip"
        accel_label = BACKENDS[accel]
        lines = [
            f"# 2.3 多卡性能与资源利用率测试（{HOSTS.get(self.host, self.host)} 机器）",
            "",
            f"电路：Groth16 全电路 × 全密度　规模：2^20 ~ 2^26　后端：CPU、4×{accel_label}",
            "",
            f"| 电路 | 密度 | 规模 | CPU 吞吐 (Proof/s) | 4卡吞吐 (Proof/s) | 4卡延迟 (ms) | 加速比 | 设备利用率 | 证明生成 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        rows = sorted(
            self.rows,
            key=lambda r: (CIRCUIT_ORDER.index(r["circuit"]),
                           DENSITY_ORDER.index(r["density"]),
                           r["scale"]))
        for r in rows:
            cards = r.get("cards", 1)
            cpu_ms = self._cpu_2_2_ms(r["circuit"], r["density"], r["scale"])
            cpu_tp = 1000.0 / cpu_ms if cpu_ms else None
            acc_tp = (cards * 1000.0 / r["prove_ms"]) if r["prove_ms"] else None
            speedup = acc_tp / cpu_tp if (acc_tp and cpu_tp) else None
            lines.append(
                f"| {CIRCUIT_LABELS_2_2.get(r['circuit'], r['circuit'])} | "
                f"{DENSITY_LABELS.get(r['density'], r['density'])} | 2^{r['scale']} | "
                f"{self._rate(cpu_tp)} | {self._rate(acc_tp)} | {self._ms(r['prove_ms'])} | "
                f"{self._speedup(speedup)} | {self._pct(r['util_avg_90'])} | "
                f"{'通过' if r['ok'] else '失败'} |"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_md_3(self, path: Path):
        """指标 3 报告：2^30 规模下的 CPU 吞吐、集群吞吐、加速比与设备利用率。

        CPU 基线由 0 项中 2.2 的 CPU 实测结果外推得到；集群延迟按 2^24 重复
        2^6 轮后再除以卡数（GPU 3×4=12，DCU 2×8=16），吞吐即其倒数。
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# 3 分布式集群性能测试（{HOSTS.get(self.host, self.host)} 机器）",
            "",
            "| 应用 | 规模 | CPU 吞吐 (Proof/s) | 集群吞吐 (Proof/s) | 加速比 | 设备利用率 | 是否通过 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for r in self.rows:
            cpu_ms = self._cpu_2_2_ms(r["circuit"], r["density"], r["scale"])
            cpu_tp = 1000.0 / cpu_ms if cpu_ms else None
            cards = r.get("cards", 1) * r.get("nodes", 1)
            # 2^24 证明数折算成 2^30 等价证明数，再求单个 2^30 延迟（即“除以卡数”）。
            proofs = r.get("units", 1) * cards / (1 << (r["scale"] - 24))
            cluster_ms = r["prove_ms"] / proofs if (r["prove_ms"] and proofs) else None
            cluster_tp = 1000.0 / cluster_ms if cluster_ms else None
            speedup = cluster_tp / cpu_tp if (cpu_tp and cluster_tp) else None
            lines.append(
                f"| {APP_LABELS.get(r['circuit'], r['circuit'])} | 2^{r['scale']} | "
                f"{self._rate(cpu_tp)} | {self._rate(cluster_tp)} | "
                f"{self._speedup(speedup)} | {self._pct(r['util_avg_90'])} | "
                f"{'通过' if r['ok'] else '失败'} |"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_md_0(self, path: Path):
        """0 项报告：集中列出所有 CPU 基准，并写出供其他指标复用的缓存。"""
        path.parent.mkdir(parents=True, exist_ok=True)
        cpu_rows = [r for r in self.rows if r["backend"] == "cpu"]
        cpu_2_1 = [r for r in cpu_rows if r["scale"] is None]
        cpu_2_2 = [r for r in cpu_rows if r["scale"] is not None]
        cpu_2_2.sort(
            key=lambda r: (CIRCUIT_ORDER.index(r["circuit"]),
                           DENSITY_ORDER.index(r["density"]),
                           r["scale"]))

        lines = [
            f"# 0 CPU 基准测试（{HOSTS.get(self.host, self.host)} 机器）",
            "",
            "## 0.1 指标 2.1 的 CPU 协议基线",
            "",
            "| 协议 | 电路 | CPU 证明生成 (ms) | 验证结果 |",
            "| --- | --- | ---: | --- |",
        ]
        for r in cpu_2_1:
            lines.append(
                f"| {PROTOCOLS.get(r['protocol'], r['protocol'])} | "
                f"{CIRCUIT_LABELS.get(r['circuit'], r['circuit'])} | "
                f"{self._ms(r['prove_ms'])} | {'通过' if r['ok'] else '失败'} |"
            )
        lines += [
            "",
            "## 0.2 指标 2.2 / 2.3 的 CPU 规模基线",
            "",
            "| 电路 | 密度 | 规模 | CPU 吞吐 (Proof/s) | 证明生成 |",
            "| --- | --- | ---: | ---: | --- |",
        ]
        for r in cpu_2_2:
            throughput = 1000.0 / r["prove_ms"] if r["prove_ms"] else None
            lines.append(
                f"| {CIRCUIT_LABELS_2_2.get(r['circuit'], r['circuit'])} | "
                f"{DENSITY_LABELS.get(r['density'], r['density'])} | 2^{r['scale']} | "
                f"{self._rate(throughput)} | {'通过' if r['ok'] else '失败'} |"
            )
        lines += [
            "",
            "说明：",
            "",
            "- 指标 2.3 与指标 2.2 共用上述 CPU 规模基线，不重复执行。",
            "- 指标 3 复用上述 full 密度的 2^24 CPU 基线，在对应报告中外推至 2^30。",
            "- 指标 2.2 / 2.3 中 2^25 ~ 2^26 的 CPU 数据由 2^24 实测值外推。",
        ]
        if self.host == "cpu":
            lines.append(
                "- 本结果由纯 CPU 主机生成；GPU/DCU 机器缺少自己的 0 项结果时，"
                "会自动回退读取 results/0/cpu.json。")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        cache = {
            "host": self.host,
            "rows": [
                {
                    "protocol": r["protocol"],
                    "circuit": r["circuit"],
                    "backend": r["backend"],
                    "density": r["density"],
                    "scale": r["scale"],
                    "prove_ms": r["prove_ms"],
                    "ok": r["ok"],
                }
                for r in cpu_rows
            ],
        }
        path.with_suffix(".json").write_text(
            json.dumps(cache, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")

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
