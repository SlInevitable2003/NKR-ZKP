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
