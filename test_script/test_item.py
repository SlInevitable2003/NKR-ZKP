from test_script.test_case import TestCase

BINS = {
    "groth16": "build/groth16/bin",
    "plonk": "build/plonk/bin",
    "stark": "protocols/stark/winterfell/target/release/winterfell",
}
CIRCUITS = {
    "matmul": ("matmul 100", "matmul_100", "matrix-mul -n 128"),
    "fibonacci": ("fibonacci 1048576", "fibonacci_1048576", "fib -n 1048576"),
    "poseidon": ("poseidon 2048", "poseidon_2048", "poseidon -n 1024"),
    "sql": ("sql-aggregate 1024", "sql_aggregate_1024", "sql -n 1024"),
}
STARK_THREADS = {"cpu": 1, "cuda": 4, "hip": 3}
PLATFORMS = {"gpu": ["cpu", "cuda"], "dcu": ["cpu", "hip"], "cpu": ["cpu"]}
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


def setup_cmds(backends: list[str]) -> list[str]:
    accel = next((b for b in backends if b != "cpu"), "cpu")
    cmds = [f"{BINS['groth16']}/groth16-setup --profile --backend {accel} {CIRCUITS[c][1]}.bin"
            for c in CIRCUITS]
    cmds += [f"{BINS['plonk']}/plonk-setup --profile --backend cpu {CIRCUITS[c][1]}.bin"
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
    backends = PLATFORMS[host]
    cases = [
        TestCase(protocol, circuit, backend, case_cmds(protocol, circuit, backend), CHECKS[protocol])
        for protocol in ("groth16", "plonk", "stark")
        for backend in backends
        for circuit in CIRCUITS
    ]
    return TestItem("2.1", "零知识证明硬件加速器支持的算法种类",
                    "Groth16/Plonk/zkSTARK 多协议支持",
                    gen_cmds() + setup_cmds(backends), cases)


G16 = BINS["groth16"]
DATA = "build/groth16/data"
SCALES = [20, 21, 22, 23, 24, 25, 26]
DENSITIES = ["full", "hybrid", "sparse"]

# key: (gen case 名, 产物 stem 前缀)
CIRCUIT_SPECS = {
    "matmul":    ("matmul",        "matmul"),
    "fibonacci": ("fibonacci",     "fibonacci"),
    "poseidon":  ("poseidon",      "poseidon"),
    "sql":       ("sql-aggregate", "sql_aggregate"),
}

# "规模 2^N" -> 各电路 -gen 参数。R1CS 行数由 gen 向上填充到最近的 2 的幂，
# 下值均落在 (2^(N-1), 2^N]，故填充后恰好 = 2^N。
SCALE_PARAMS = {
    "matmul":    {20: 101, 21: 127, 22: 160, 23: 202, 24: 255, 25: 322, 26: 406},
    "fibonacci": {20: 1048576, 21: 2097152, 22: 4194304, 23: 8388608,
                  24: 16777216, 25: 33554432, 26: 67108864},
    "poseidon":  {20: 2388, 21: 4777, 22: 9554, 23: 19108,
                  24: 38216, 25: 76433, 26: 152867},
    "sql":       {20: 1024, 21: 2048, 22: 4096, 23: 8192,
                  24: 16384, 25: 32768, 26: 65536},
}


def stem(circuit: str, scale: int, density: str) -> str:
    _, prefix = CIRCUIT_SPECS[circuit]
    base = f"{prefix}_{SCALE_PARAMS[circuit][scale]}"
    return base if density == "full" else f"{base}_{density}"


def gen_cmds_2_2() -> list[str]:
    cmds = []
    for circuit, (case, _) in CIRCUIT_SPECS.items():
        densities = ["full"] if circuit == "fibonacci" else DENSITIES
        for scale in SCALES:
            for density in densities:
                flag = "" if density == "full" else f"--density {density} "
                cmds.append(f"{G16}/groth16-gen {flag}{case} {SCALE_PARAMS[circuit][scale]}")
    return cmds


def setup_cmds_2_2(backends: list[str]) -> list[str]:
    accel = next((b for b in backends if b != "cpu"), "cpu")
    pin = "CUDA_VISIBLE_DEVICES=0 " if accel == "cuda" else (
        "ROCR_VISIBLE_DEVICES=0 " if accel == "hip" else "")
    cmds = []
    for circuit in CIRCUIT_SPECS:
        densities = ["full"] if circuit == "fibonacci" else DENSITIES
        for scale in SCALES:
            full = stem(circuit, scale, "full")
            # PK/VK 与密度无关，只 setup full 一次
            cmds.append(f"{pin}{G16}/groth16-setup --profile --backend {accel} {full}.bin")
            for density in densities:
                if density == "full":
                    continue
                s = stem(circuit, scale, density)
                cmds.append(f"ln -sf {full}.pk.bin {DATA}/{s}.pk.bin")
                cmds.append(f"ln -sf {full}.vk.bin {DATA}/{s}.vk.bin")
    return cmds


def case_cmds_2_2(circuit: str, scale: int, density: str, backend: str) -> list[tuple[str, str]]:
    pin = "CUDA_VISIBLE_DEVICES=0 " if backend == "cuda" else (
        "ROCR_VISIBLE_DEVICES=0 " if backend == "hip" else "")
    s = stem(circuit, scale, density)
    return [
        (f"{pin}{G16}/groth16-prove --profile --backend {backend} {s}.bin", "prove"),
        (f"{G16}/groth16-verify --profile {s}.bin", "verify"),
    ]


def build_item_2_2(host: str) -> TestItem:
    backends = PLATFORMS[host]
    cases = [
        TestCase("groth16", circuit, backend,
                 case_cmds_2_2(circuit, scale, density, backend),
                 CHECKS["groth16"],
                 density=density, scale=scale,
                 monitor_backend=backend if backend in ("cuda", "hip") else None)
        for circuit in CIRCUIT_SPECS
        for scale in SCALES
        for density in (["full"] if circuit == "fibonacci" else DENSITIES)
        for backend in backends
    ]
    return TestItem("2.2", "单硬件加速卡证明生成性能与资源利用率",
                    "Groth16 全电路 × 全密度 × 2^20~2^26",
                    gen_cmds_2_2() + setup_cmds_2_2(backends), cases)
