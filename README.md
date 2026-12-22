# 校园流言扩散的图遍历优化与多进程仿真（Campus Rumor Parallel Simulation）

本仓库为深圳大学研究生课程《大数据并行算法（CS4017E）》期末课程论文 **《校园流言扩散的图遍历优化与多进程仿真》** 的配套源代码、单元测试与原始实验数据。

## 仓库结构

```text
.
├── src/campus_sim/
│   ├── rumor_spread.py         # 流言传播规则、邻接表构建与扫描/活跃前沿信号求解
│   ├── rumor_benchmark.py      # 离线多规模图遍历与多进程性能基准评测程序
│   ├── domain.py               # 确定性哈希随机数与边界裁剪工具
│   └── ...                     # CampusSimulation 完整场景与 Web 工作台源码
├── tests/
│   └── test_rumor_benchmark.py # 来源优先级、单人末班、强度边界与多进程等价性测试
├── runs/rumor-benchmark/
│   ├── benchmark.csv           # 100 / 1,000 / 10,000 节点三档规模汇总结果
│   └── benchmark.json          # 完整逐轮观测、运行环境、源码与图 SHA-256 指纹
├── case.json                   # 论文表 1 两班 10 人五日校园实例配置
├── results/case/               # 表 1 与图 2 对应的实际运行输出（events / summary / report）
├── configs/                    # 校园仿真预设配置
├── pyproject.toml
└── 复现说明.txt
```

## 核心性能结果（`runs/rumor-benchmark/benchmark.csv`）

固定负载：20 个模拟日 × 16 个行为种子（11–26），传播强度 0.65，图种子 2026（平均度数约 6.37）。全套 3 种规模共 **816 次**逐种子 SHA-256 轨迹摘要与响应计数校验全部一致。

### 10,000 节点规模（31,784 条无向边）

| 实验配置 | 中位墙钟耗时 (s) | 三轮范围 [min, max] (s) | 信号累计耗时 (s) | 吞吐量 (种子/s) | 相对活跃单进程加速比 | 并行效率 | 相对重建基线总加速比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 重建扫描（1 进程） | 37.629 | [36.679, 40.985] | 14.229 | 0.43 | 0.67× | — | 1.00× |
| 缓存扫描（1 进程） | 32.504 | [32.251, 32.622] | 9.594 | 0.49 | 0.78× | — | 1.16× |
| 活跃前沿（1 进程） | 25.361 | [24.948, 26.900] | 2.229 | 0.63 | 1.00× | 100.0% | 1.48× |
| 活跃前沿（2 进程） | 13.340 | [13.109, 14.239] | 2.260 | 1.20 | 1.90× | 95.1% | 2.82× |
| 活跃前沿（4 进程） | 7.363 | [6.939, 7.572] | 2.470 | 2.17 | 3.44× | 86.1% | 5.11× |
| 活跃前沿（8 进程） | 4.290 | [4.140, 5.645] | 2.503 | 3.73 | 5.91× | 73.9% | 8.77× |

## 快速复现

### 1. 复现性能基准实验（仅需 Python 3.12+ 标准库）

```bash
PYTHONPATH=src python3 -m campus_sim.rumor_benchmark runs/rumor-repro
```

运行完成后，可在 `runs/rumor-repro/benchmark.csv` 与 `benchmark.json` 中核对中位耗时、加速比、吞吐量与逐种子 SHA-256 摘要（与 `runs/rumor-benchmark/` 中的正式数据比对）。

### 2. 运行单元测试

```bash
PYTHONPATH=src pytest tests/test_rumor_benchmark.py
```

### 3. 复现表 1 两班校园案例（需 Linux 环境及 `pyproject.toml` 中的 Society0 依赖）

```bash
python3 -m pip install -e .
campus-sim run --config case.json --seed 11 --days 5 --output runs/case-repro
campus-sim trajectory-report runs/case-repro
```
