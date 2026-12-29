import shutil
import subprocess
from pathlib import Path

from test_script.report import Report, load_cpu_baselines
from test_script.test_item import build_item_0, build_item_2_1, build_item_2_2, build_item_2_3, build_item_3


print("国家重点研发计划重点专项课题测试")
print("课题名称: 零知识证明硬件加速技术")
print("课题编号: 课题二")
print("课题承担单位: 华中科技大学")

print("本程序涵盖课题成果的代码库(软件工程)交付物\n\t(2) 支持多种零知识证明的 CPU/GPU/DCU统一计算平台\n\t(3) Groth16协议的多节点GPU/DCU集群分布式加速计算系统")
print("本程序覆盖考核指标 2.1, 2.2, 2.3, 3")
print("0 项集中执行 CPU 基准，2.1/2.2/2.3/3 复用其结果")


def detect_host() -> str:
    if shutil.which("nvidia-smi") and subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0:
        return "gpu"
    if shutil.which("rocm-smi") or shutil.which("amd-smi"):
        return "dcu"
    return "cpu"


def run_item(item, host: str, write_md) -> None:
    """所有考核指标共用的执行流程：prepare → 逐用例 → 写报告 → 汇总。"""
    print(f"[{item.idx}] {item.name}  host={host}  cases={len(item.cases)}", flush=True)

    cpu_baselines = None
    if item.idx != "0":
        cpu_baselines = load_cpu_baselines(host)
        if cpu_baselines is None:
            # 85 系列 CPU 的基准可能还没跑；这时先正常执行，CPU 列显示 "-"。
            print(f"[warn] 未找到 CPU 基线 results/0/{host}.json（或 results/0/cpu.json）；"
                  f"CPU 列将显示 '-'", flush=True)

    for cmd in item.prepare:
        # 与用例命令同样的回显格式，输出直接继承到日志。
        print(f"[cmd] {item.idx} | prepare: {cmd}", flush=True)
        if subprocess.run(cmd, shell=True).returncode != 0:
            raise SystemExit(f"[prepare] 失败: {cmd}")

    report = Report(host, cpu_baselines)
    for case in item.cases:
        switch = report.add(case.run())
        if switch:
            print(f"[switch] {switch['prev']} -> {switch['next']}  {switch['ms']:.3f} ms", flush=True)

    path = Path("results") / item.idx / f"{host}.md"
    write_md(report, path)
    passed = sum(1 for r in report.rows if r["ok"])
    print(f"[result] {passed}/{len(report.rows)} 通过", flush=True)
    print(f"[report] {path}", flush=True)
    if item.idx == "0":
        print(f"[cache] {path.with_suffix('.json')}", flush=True)


def run_0(host: str):
    run_item(build_item_0(host), host, Report.write_md_0)


def run_2_1(host: str):
    run_item(build_item_2_1(host), host, Report.write_md)


def run_2_2(host: str):
    run_item(build_item_2_2(host), host, Report.write_md_2_2)


def run_2_3(host: str):
    run_item(build_item_2_3(host), host, Report.write_md_2_3)


def run_3(host: str):
    run_item(build_item_3(host), host, Report.write_md_3)


def main():
    host = detect_host()
    print(f"当前测试主机: {host.upper()}")
    while True:
        if host == "cpu":
            print("纯 CPU 主机只执行 0 项 CPU 基线")
            print("选择需要测试的考核指标: (0) CPU基线")
        else:
            print("选择需要测试的考核指标: (0) CPU基线 (a) 2.1 (b) 2.2 (c) 2.3 (d) 3")
        choice = input()
        if choice == '0':
            run_0(host)
        elif host == "cpu":
            print("CPU 主机只支持 0 项 CPU 基线")
            continue
        elif choice == 'a':
            run_2_1(host)
        elif choice == 'b':
            run_2_2(host)
        elif choice == 'c':
            run_2_3(host)
        elif choice == 'd':
            run_3(host)
        else:
            continue
        print("指标测试完成, 继续测试或退出? (a) 继续 (b) 退出")
        if input() != 'a':
            break


if __name__ == "__main__":
    main()
