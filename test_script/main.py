import shutil
import subprocess
from pathlib import Path

from test_script.report import Report
from test_script.test_item import build_item_2_1, build_item_2_2, build_item_2_3, build_item_3


print("国家重点研发计划重点专项课题测试")
print("课题名称: 零知识证明硬件加速技术")
print("课题编号: 课题二")
print("课题承担单位: 华中科技大学")

print("本程序涵盖课题成果的代码库(软件工程)交付物\n\t(2) 支持多种零知识证明的 CPU/GPU/DCU统一计算平台\n\t(3) Groth16协议的多节点GPU/DCU集群分布式加速计算系统")
print("本程序覆盖考核指标 2.1, 2.2, 2.3, 3")


def detect_host() -> str:
    if shutil.which("nvidia-smi") and subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0:
        return "gpu"
    if shutil.which("rocm-smi") or shutil.which("amd-smi"):
        return "dcu"
    return "cpu"


def run_2_1(host: str):
    item = build_item_2_1(host)
    print(f"[{item.idx}] {item.name}  host={host}  cases={len(item.cases)}")

    for cmd in item.prepare:
        print(f"[prepare] {cmd}", flush=True)
        if subprocess.run(cmd, shell=True).returncode != 0:
            raise SystemExit(f"[prepare] 失败: {cmd}")

    report = Report(host)
    for case in item.cases:
        switch = report.add(case.run())
        if switch:
            print(f"[switch] {switch['prev']} -> {switch['next']}  {switch['ms']:.3f} ms", flush=True)

    path = Path("results/2.1") / f"{host}.md"
    report.write_md(path)
    passed = sum(1 for r in report.rows if r["ok"])
    print(f"[result] {passed}/{len(report.rows)} 通过")
    print(f"[report] {path}")


def run_2_2(host: str):
    item = build_item_2_2(host)
    print(f"[{item.idx}] {item.name}  host={host}  cases={len(item.cases)}")

    for cmd in item.prepare:
        print(f"[prepare] {cmd}", flush=True)
        if subprocess.run(cmd, shell=True).returncode != 0:
            raise SystemExit(f"[prepare] 失败: {cmd}")

    report = Report(host)
    for case in item.cases:
        switch = report.add(case.run())
        if switch:
            print(f"[switch] {switch['prev']} -> {switch['next']}  {switch['ms']:.3f} ms", flush=True)

    path = Path("results/2.2") / f"{host}.md"
    report.write_md_2_2(path)
    passed = sum(1 for r in report.rows if r["ok"])
    print(f"[result] {passed}/{len(report.rows)} 通过")
    print(f"[report] {path}")


def run_2_3(host: str):
    item = build_item_2_3(host)
    print(f"[{item.idx}] {item.name}  host={host}  cases={len(item.cases)}")

    for cmd in item.prepare:
        print(f"[prepare] {cmd}", flush=True)
        if subprocess.run(cmd, shell=True).returncode != 0:
            raise SystemExit(f"[prepare] 失败: {cmd}")

    report = Report(host)
    for case in item.cases:
        switch = report.add(case.run())
        if switch:
            print(f"[switch] {switch['prev']} -> {switch['next']}  {switch['ms']:.3f} ms", flush=True)

    path = Path("results/2.3") / f"{host}.md"
    report.write_md_2_3(path)
    passed = sum(1 for r in report.rows if r["ok"])
    print(f"[result] {passed}/{len(report.rows)} 通过")
    print(f"[report] {path}")


def run_3(host: str):
    if host == "cpu":
        print("[3] 指标 3 需要 GPU 或 DCU 主机，当前为 CPU 机器")
        return
    item = build_item_3(host)
    print(f"[{item.idx}] {item.name}  host={host}  cases={len(item.cases)}")

    for cmd in item.prepare:
        print(f"[prepare] {cmd}", flush=True)
        if subprocess.run(cmd, shell=True).returncode != 0:
            raise SystemExit(f"[prepare] 失败: {cmd}")

    report = Report(host)
    for case in item.cases:
        switch = report.add(case.run())
        if switch:
            print(f"[switch] {switch['prev']} -> {switch['next']}  {switch['ms']:.3f} ms", flush=True)

    path = Path("results/3") / f"{host}.md"
    report.write_md_3(path)
    passed = sum(1 for r in report.rows if r["ok"])
    print(f"[result] {passed}/{len(report.rows)} 通过")
    print(f"[report] {path}")


def main():
    host = detect_host()
    print(f"当前测试主机: {host.upper()}")
    while True:
        print("选择需要测试的考核指标: (a) 2.1 (b) 2.2 (c) 2.3 (d) 3")
        choice = input()
        if choice == 'a':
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
