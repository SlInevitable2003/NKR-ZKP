from pathlib import Path

HOSTS = {"gpu": "GPU", "dcu": "DCU", "cpu": "CPU"}
BACKENDS = {"cpu": "CPU", "cuda": "GPU", "hip": "DCU"}
PROTOCOLS = {"groth16": "Groth16", "plonk": "PLONK", "stark": "zkSTARK"}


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
        backends = "、".join(dict.fromkeys(BACKENDS.get(r["backend"], r["backend"]) for r in self.rows))
        lines = [
            f"# 2.1 多协议支持测试（{HOSTS.get(self.host, self.host)} 机器）",
            "",
            f"规模：2^20　后端：{backends}",
            "",
            "| 协议 | 电路 | 后端 | 证明生成 (ms) | 实际耗时 (ms) | 验证 |",
            "| --- | --- | --- | ---: | ---: | --- |",
        ]
        for r in self.rows:
            prove = f"{r['prove_ms']:.1f}" if r["prove_ms"] is not None else "-"
            wall = f"{r['wall_ms']:.1f}" if r["wall_ms"] is not None else "-"
            lines.append(
                f"| {PROTOCOLS.get(r['protocol'], r['protocol'])} | {r['circuit']} | "
                f"{BACKENDS.get(r['backend'], r['backend'])} | {prove} | {wall} | "
                f"{'通过' if r['ok'] else '失败'} |"
            )
        lines += ["", "## 协议切换", "", "| 切换 | 用时 (ms) |", "| --- | ---: |"]
        for s in self.switches:
            lines.append(
                f"| {PROTOCOLS.get(s['prev'], s['prev'])} → {PROTOCOLS.get(s['next'], s['next'])} "
                f"| {s['ms']:.3f} |"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
