from test_script.test_case import TestCase

BINS = {
    "groth16": "build/groth16/bin",
    "plonk": "build/plonk/bin",
    "stark": "protocols/stark/winterfell/target/release/winterfell",
}
CIRCUITS = {
    "matmul": ("matmul 100", "matmul_100", "matrix-mul -n 128"),
    # 2.1 固定 2^20：Groth16 的 Fibonacci 行 = steps-1、列 = steps+2，
    # steps 取 2^20-3 才能让行列都填充到 2^20；PLONK 的 domain = 3 + steps，
    # 此时也正好是 2^20。STARK 的 -n 是轨迹长度，与 R1CS 无关，保持不变。
    "fibonacci": ("fibonacci 1048573", "fibonacci_1048573", "fib -n 1048576"),
    "poseidon": ("poseidon 2048", "poseidon_2048", "poseidon -n 1024"),
    "sql": ("sql-aggregate 1024", "sql_aggregate_1024", "sql -n 1024"),
}
STARK_THREADS = {"cpu": 1, "cuda": 4, "hip": 3}
# 暂时只保留加速器测试：GPU 主机跑 CUDA，DCU 主机跑 HIP。
PLATFORMS = {"gpu": "cuda", "dcu": "hip", "cpu": "cpu"}
CHECKS = {
    "groth16": [("验证", r"Proof verification succeeded\.")],
    "plonk": [("验证", r"Proof verification succeeded\.")],
    "stark": [("验证", r"Proof verified")],
}


class TestItem:
    idx: str
    name: str
    description: str

    prepare: list[str]
    cases: list[TestCase]

    def __init__(self, idx: str, name: str, description: str,
                 prepare: list[str] | None = None, cases: list[TestCase] | None = None):
        self.idx = idx
        self.name = name
        self.description = description
        self.prepare = prepare or []
        self.cases = cases or []

    def __str__(self) -> str:
        return f"{self.name} ({len(self.cases)} 个用例)"


def gen_cmds() -> list[str]:
    return [f"{BINS[p]}/{p}-gen {CIRCUITS[c][0]}"
            for p in ("groth16", "plonk") for c in CIRCUITS]


def setup_cmds(accel: str) -> list[str]:
    cmds = [f"{BINS['groth16']}/groth16-setup --profile --backend {accel} {CIRCUITS[c][1]}.bin"
            for c in CIRCUITS]
    # PLONK 的 CUDA/HIP Setup 内部委托 CPU 实现，这里仍走加速器后端入口。
    cmds += [f"{BINS['plonk']}/plonk-setup --profile --backend {accel} {CIRCUITS[c][1]}.bin"
             for c in CIRCUITS]
    return cmds


def case_cmds(protocol: str, circuit: str, backend: str) -> list[tuple[str, str]]:
    if protocol == "stark":
        threads = STARK_THREADS[backend]
        return [(f"RAYON_NUM_THREADS={threads} {BINS['stark']} {CIRCUITS[circuit][2]} --profile", "prove")]
    stem = CIRCUITS[circuit][1]
    return [
        (f"{BINS[protocol]}/{protocol}-prove --profile --backend {backend} {stem}.bin", "prove"),
        (f"{BINS[protocol]}/{protocol}-verify --profile {stem}.bin", "verify"),
    ]


def build_item_2_1(host: str) -> TestItem:
    accel = PLATFORMS[host]
    cases = [
        TestCase(protocol, circuit, accel, case_cmds(protocol, circuit, accel), CHECKS[protocol])
        for protocol in ("groth16", "plonk", "stark")
        for circuit in CIRCUITS
    ]
    return TestItem("2.1", "零知识证明硬件加速器支持的算法种类",
                    "Groth16/Plonk/zkSTARK 多协议支持",
                    gen_cmds() + setup_cmds(accel), cases)


G16 = BINS["groth16"]
DATA = "build/groth16/data"
SCALES = [20, 21, 22, 23, 24, 25, 26]
DENSITIES = ["full", "hybrid", "sparse"]
# CPU 基线按 2^24 实测、更高规模由报告线性外推；GPU/DCU 侧按 2^24 封顶，
# 更大规模用重复执行 2^24 任务来构造。
CPU_BASELINE_MAX_SCALE = 24
CPU_BASELINE_SCALES = [scale for scale in SCALES if scale <= CPU_BASELINE_MAX_SCALE]

# key: (gen case 名, 产物 stem 前缀)
CIRCUIT_SPECS = {
    "matmul":    ("matmul",        "matmul"),
    "fibonacci": ("fibonacci",     "fibonacci"),
    "poseidon":  ("poseidon",      "poseidon"),
    "sql":       ("sql-aggregate", "sql_aggregate"),
}

# "规模 2^N" -> 各电路 -gen 参数。规模指电路本身：wire 数（列）和 gate 数（行）
# 都约 2^N，即 R1CS 的行列由 gen 向上填充到最近的 2 的幂后都等于 2^N。
# 下值保证 num_rows 和 num_cols 都落在 (2^(N-1), 2^N]。
SCALE_PARAMS = {
    "matmul":    {20: 100, 21: 127, 22: 160, 23: 202, 24: 255, 25: 321, 26: 405},
    "fibonacci": {20: 1048573, 21: 2097149, 22: 4194301, 23: 8388605,
                  24: 16777213, 25: 33554429, 26: 67108861},
    "poseidon":  {20: 2377, 21: 4755, 22: 9510, 23: 19021,
                  24: 38043, 25: 76087, 26: 152174},
    "sql":       {20: 1024, 21: 2048, 22: 4096, 23: 8192,
                  24: 16384, 25: 32768, 26: 65536},
}


def stem(circuit: str, scale: int, density: str) -> str:
    _, prefix = CIRCUIT_SPECS[circuit]
    base = f"{prefix}_{SCALE_PARAMS[circuit][scale]}"
    return base if density == "full" else f"{base}_{density}"


def case_cmds_2_2(circuit: str, scale: int, density: str, accel: str, cards: int = 1) -> list[tuple[str, str]]:
    es = min(scale, 24)
    reps = 1 << (scale - es)
    case, _ = CIRCUIT_SPECS[circuit]
    param = SCALE_PARAMS[circuit][es]
    flag = "" if density == "full" else f"--density {density} "
    s = stem(circuit, es, density)
    cmds = [
        (f"{G16}/groth16-gen {flag}{case} {param}", "gen"),
        (f"{G16}/groth16-setup --profile --backend {accel} {s}.bin", "setup"),
    ]
    cmds += [(f"{G16}/groth16-prove --profile --backend {accel} {s}.bin", "prove")] * (reps * cards)
    cmds += [
        (f"rm -f {DATA}/{s}.bin {DATA}/{s}.witness.bin {DATA}/{s}.pk.bin "
         f"{DATA}/{s}.vk.bin {DATA}/{s}.proof.bin", "cleanup"),
    ]
    return cmds


def cpu_case_cmds_2_2(circuit: str, scale: int, density: str,
                      accel: str) -> list[tuple[str, str]]:
    """仅运行 CPU 证明的 2.2/2.3 基线用例。"""
    case, _ = CIRCUIT_SPECS[circuit]
    param = SCALE_PARAMS[circuit][scale]
    flag = "" if density == "full" else f"--density {density} "
    s = stem(circuit, scale, density)
    return [
        (f"{G16}/groth16-gen {flag}{case} {param}", "gen"),
        (f"{G16}/groth16-setup --profile --backend {accel} {s}.bin", "setup"),
        (f"{G16}/groth16-prove --profile --backend cpu {s}.bin", "prove"),
        (f"rm -f {DATA}/{s}.bin {DATA}/{s}.witness.bin {DATA}/{s}.pk.bin "
         f"{DATA}/{s}.vk.bin {DATA}/{s}.proof.bin", "cleanup"),
    ]


def build_item_2_2(host: str) -> TestItem:
    accel = PLATFORMS[host]
    cases = [
        TestCase("groth16", circuit, accel,
                 case_cmds_2_2(circuit, scale, density, accel),
                 [],
                 density=density, scale=scale,
                 monitor_backend=accel)
        for circuit in CIRCUIT_SPECS
        for scale in SCALES
        for density in (["full"] if circuit == "fibonacci" else DENSITIES)
    ]
    return TestItem("2.2", "单硬件加速卡证明生成性能与资源利用率",
                    "Groth16 全电路 × 全密度 × 2^20~2^26", None, cases)


def build_item_2_3(host: str) -> TestItem:
    accel = PLATFORMS[host]
    cases = [
        TestCase("groth16", circuit, accel,
                 case_cmds_2_2(circuit, scale, density, accel, cards=4),
                 [],
                 density=density, scale=scale,
                 monitor_backend=accel, cards=4)
        for circuit in CIRCUIT_SPECS
        for scale in SCALES
        for density in (["full"] if circuit == "fibonacci" else DENSITIES)
    ]
    return TestItem("2.3", "多硬件加速卡证明生成性能与资源利用率",
                    "Groth16 全电路 × 全密度 × 2^20~2^26（4 卡）", None, cases)


# 指标 3：单机单卡模拟分布式集群。集群假设固定为“节点 × 每节点卡数”。
DIST_CLUSTER = {"gpu": (3, 4), "dcu": (2, 8)}
DIST_APPS = {"poseidon": "Blockchain", "sql": "vDatabase"}
DIST_SCALE = 30
DIST_UNIT_SCALE = 24
DIST_UNITS = 1 << (DIST_SCALE - DIST_UNIT_SCALE)  # 2^6 个 2^24 拼出 2^30


def case_cmds_3(circuit: str, accel: str) -> list[tuple[str, str]]:
    """集群用 2^24 顺序跑 2^6 次，并行度由报告按卡数折算。"""
    case, _ = CIRCUIT_SPECS[circuit]
    cluster_stem = stem(circuit, DIST_UNIT_SCALE, "full")
    cmds = [
        (f"{G16}/groth16-gen {case} {SCALE_PARAMS[circuit][DIST_UNIT_SCALE]}", "gen"),
        (f"{G16}/groth16-setup --profile --backend {accel} {cluster_stem}.bin", "setup"),
    ]
    cmds += [(f"{G16}/groth16-prove --profile --backend {accel} {cluster_stem}.bin", "prove")] * DIST_UNITS
    cmds.append((f"rm -f {DATA}/{cluster_stem}.bin {DATA}/{cluster_stem}.witness.bin "
                 f"{DATA}/{cluster_stem}.pk.bin {DATA}/{cluster_stem}.vk.bin "
                 f"{DATA}/{cluster_stem}.proof.bin", "cleanup"))
    return cmds


def build_item_3(host: str) -> TestItem:
    nodes, cards = DIST_CLUSTER[host]
    accel = PLATFORMS[host]
    cases = [
        TestCase("groth16", circuit, accel,
                 case_cmds_3(circuit, accel),
                 [],
                 density="full", scale=DIST_SCALE,
                 monitor_backend=accel,
                 cards=cards, nodes=nodes, units=DIST_UNITS)
        for circuit in DIST_APPS
    ]
    return TestItem("3", "多节点集群分布式加速计算",
                    "Groth16 Blockchain/vDatabase 大规模应用（2^30）", None, cases)


def build_item_0(host: str) -> TestItem:
    """所有 CPU 基准测试项：2.1 协议基线与 2.2/2.3 共用规模基线。

    2.3 直接复用 2.2 的 CPU 基线，指标 3 复用 2.2 的 2^24 CPU 基线，
    因此 CPU 基线只需要在这里执行一次。
    """
    accel = PLATFORMS[host]
    cases = [
        TestCase(protocol, circuit, "cpu",
                 case_cmds(protocol, circuit, "cpu"),
                 CHECKS[protocol])
        for protocol in ("groth16", "plonk", "stark")
        for circuit in CIRCUITS
    ]
    cases += [
        TestCase("groth16", circuit, "cpu",
                 cpu_case_cmds_2_2(circuit, scale, density, accel),
                 [],
                 density=density, scale=scale)
        for circuit in CIRCUIT_SPECS
        for scale in CPU_BASELINE_SCALES
        for density in (["full"] if circuit == "fibonacci" else DENSITIES)
    ]
    return TestItem("0", "CPU 基准测试",
                    "2.1 与 2.2/2.3 的 CPU 基线；2.3 与指标 3 复用 2.2 基线",
                    gen_cmds() + setup_cmds(accel), cases)
