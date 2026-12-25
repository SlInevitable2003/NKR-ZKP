from pathlib import Path

HOSTS = {"gpu": "GPU", "dcu": "DCU"}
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
            f"规模：2^20　后端：{accel_label}",
            "",
            f"| 协议 | 电路 | {accel_label} 证明生成 (ms) | 验证结果 |",
            "| --- | --- | ---: | --- |",
        ]
        for r in self.rows:
            lines.append(
                f"| {PROTOCOLS.get(r['protocol'], r['protocol'])} | "
                f"{CIRCUIT_LABELS.get(r['circuit'], r['circuit'])} | "
                f"{self._ms(r['prove_ms'])} | {'通过' if r['ok'] else '失败'} |"
            )
        lines += ["", "## 协议切换", "", "| 切换 | 用时 (ms) |", "| --- | ---: |"]
        for s in self.switches:
            lines.append(
                f"| {PROTOCOLS.get(s['prev'], s['prev'])} → {PROTOCOLS.get(s['next'], s['next'])} "
                f"| {s['ms']:.3f} |"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_md_2_2(self, path: Path):
        """指标 2.2 报告：吞吐（Proof/s）+ 设备利用率。"""
        path.parent.mkdir(parents=True, exist_ok=True)
        accel = "cuda" if any(r["backend"] == "cuda" for r in self.rows) else "hip"
        accel_label = BACKENDS[accel]
        lines = [
            f"# 2.2 单卡性能与资源利用率测试（{HOSTS.get(self.host, self.host)} 机器）",
            "",
            f"电路：Groth16 全电路 × 全密度　规模：2^20 ~ 2^26　后端：{accel_label}",
            "",
            f"| 电路 | 密度 | 规模 | {accel_label} 吞吐 (Proof/s) | 设备利用率 | 证明生成 |",
            "| --- | --- | ---: | ---: | ---: | --- |",
        ]
        rows = sorted(
            self.rows,
            key=lambda r: (CIRCUIT_ORDER.index(r["circuit"]),
                           DENSITY_ORDER.index(r["density"]),
                           r["scale"]))
        for r in rows:
            acc_tp = 1000.0 / r["prove_ms"] if r["prove_ms"] else None
            lines.append(
                f"| {CIRCUIT_LABELS_2_2.get(r['circuit'], r['circuit'])} | "
                f"{DENSITY_LABELS.get(r['density'], r['density'])} | 2^{r['scale']} | "
                f"{self._rate(acc_tp)} | {self._pct(r['util_avg_90'])} | "
                f"{'通过' if r['ok'] else '失败'} |"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_md_2_3(self, path: Path):
        """指标 2.3 报告：4 卡吞吐 + 4 卡延迟 + 设备利用率。"""
        path.parent.mkdir(parents=True, exist_ok=True)
        accel = "cuda" if any(r["backend"] == "cuda" for r in self.rows) else "hip"
        accel_label = BACKENDS[accel]
        lines = [
            f"# 2.3 多卡性能与资源利用率测试（{HOSTS.get(self.host, self.host)} 机器）",
            "",
            f"电路：Groth16 全电路 × 全密度　规模：2^20 ~ 2^26　后端：4×{accel_label}",
            "",
            f"| 电路 | 密度 | 规模 | 4卡吞吐 (Proof/s) | 4卡延迟 (ms) | 设备利用率 | 证明生成 |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
        rows = sorted(
            self.rows,
            key=lambda r: (CIRCUIT_ORDER.index(r["circuit"]),
                           DENSITY_ORDER.index(r["density"]),
                           r["scale"]))
        for r in rows:
            cards = r.get("cards", 1)
            acc_tp = (cards * 1000.0 / r["prove_ms"]) if r["prove_ms"] else None
            lines.append(
                f"| {CIRCUIT_LABELS_2_2.get(r['circuit'], r['circuit'])} | "
                f"{DENSITY_LABELS.get(r['density'], r['density'])} | 2^{r['scale']} | "
                f"{self._rate(acc_tp)} | {self._ms(r['prove_ms'])} | "
                f"{self._pct(r['util_avg_90'])} | {'通过' if r['ok'] else '失败'} |"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_md_3(self, path: Path):
        """指标 3 报告：2^30 规模下的集群吞吐与设备利用率。

        集群延迟按 2^24 重复 2^6 轮后再除以卡数（GPU 3×4=12，DCU 2×8=16），
        吞吐即其倒数。设备利用率与 2.2/2.3 一致：在 prove 阶段采样，取各阈值
        累计均值中仍大于 90% 的最小值，因此这里是 2^6 轮集群 prove 的合并采样结果。
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# 3 分布式集群性能测试（{HOSTS.get(self.host, self.host)} 机器）",
            "",
            "| 应用 | 规模 | 集群吞吐 (Proof/s) | 设备利用率 | 是否通过 |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
        for r in self.rows:
            cards = r.get("cards", 1) * r.get("nodes", 1)
            # 2^24 证明数折算成 2^30 等价证明数，再求单个 2^30 延迟（即“除以卡数”）。
            proofs = r.get("units", 1) * cards / (1 << (r["scale"] - 24))
            cluster_ms = r["prove_ms"] / proofs if (r["prove_ms"] and proofs) else None
            cluster_tp = 1000.0 / cluster_ms if cluster_ms else None
            lines.append(
                f"| {APP_LABELS.get(r['circuit'], r['circuit'])} | 2^{r['scale']} | "
                f"{self._rate(cluster_tp)} | {self._pct(r['util_avg_90'])} | "
                f"{'通过' if r['ok'] else '失败'} |"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    @staticmethod
    def _ms(value):
        return f"{value:.1f}" if value is not None else "-"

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
