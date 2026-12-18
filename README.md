# sdf-boundary-curvature

基于符号距离场的医学影像边界几何特征计算：局部曲率测量的误差传播、稳定带宽与结构保留。

复现代码与图件绘图脚本。仓库不含原始医学影像、患者数据、稿件或运行结果存档。

## 目录结构

```
Code/
  sdfgeo/        核心库：网格、SDF、曲率估计（M0–M5）、扰动、评估、选尺
  scripts/       全部实验与分析脚本（run_*.py、audit_*.py、export_*.py）
  tests/         回归测试（pytest，25 项）
figures/         12 个图件包：plot.py 与绘图所需输入表
```

## 依赖

Python 3.12，NumPy、SciPy、pandas、scikit-image、nibabel、shapely、circle-fit、remotezip、pyarrow、matplotlib、pytest。

```bash
pip install numpy scipy pandas scikit-image nibabel shapely circle-fit remotezip pyarrow matplotlib pytest
```

## 数据准备

原始数据受各自许可约束，不随仓库分发。

- **ACDC**：运行 `python3 Code/scripts/fetch_acdc.py`，数据落盘到 `Data/ACDC/`；脚本按 `Code/scripts/*.py` 中的相对约定读取 `../Data/ACDC/training/patient*/`。
- **QUBIQ 肾脏**：运行 `python3 Code/scripts/fetch_qubiq_kidney.py`，数据落盘到 `Data/QUBIQ/kidney/`。

数据目录需位于 `Code/` 的同级目录（即仓库根下的 `Data/`）。

## 运行

脚本默认在 `Code/runs/<实验名>_<时间戳>/` 下写出结果。

```bash
cd Code
python3 -m pytest -q
python3 scripts/run_e1.py
python3 scripts/run_e3_pilot.py
python3 scripts/run_scale_map_strat.py
python3 scripts/run_observer_pairs.py
python3 scripts/run_v10_headline.py      # 依赖 grid_final 的 stage1 缓存
python3 scripts/run_grid_final.py        # 实验 A：离散/连续/直接验证
python3 scripts/run_analytic_truth.py    # 实验 B：解析真值验证
python3 scripts/run_methods_acdc100.py
python3 scripts/run_replica_holdout.py
python3 scripts/audit_numbers_v10.py
```

`run_grid_final.py` 与 `run_v10_headline.py` 共用 `Code/runs/grid_final_cache/stage1.pkl` 缓存；首次运行 `run_grid_final.py` 会生成该缓存。部分 v10 汇总脚本（`run_dual_reference_final.py`、`run_v10_pairdiff.py`、`run_v10_methods_compare.py`、`run_v10_summaries.py`、`audit_numbers_v10.py`）读取先前运行产生的存档目录（如 `E1anchors_*`、`dual_ref_*`、`methods_acdc100_*`），需按 README 上方顺序先完成相应运行。

## 图件

每个图件包在 `figures/<name>/code/plot.py`，读取同目录下的输入表，输出路径由环境变量 `FIGURE_OUT` 指定：

```bash
cd figures
FIGURE_OUT=fig3.png python3 fig-dual-reference/code/plot.py
```

正文图与图件包的对应关系：

| 正文图 | 图件包 |
| --- | --- |
| 图 1 | `fig-acdc-data` |
| 图 2 | `fig-dice-curvature-decoupling` |
| 图 3 | `fig-dual-reference` |
| 图 4 | `fig-real-mask-instability` |
| 图 5 | `fig-measurement-floor` |
| 图 6 | `fig-observer-ensemble` |
| 图 7 | `fig-retention-at-bandwidth` |
| 图 8 | `fig-grid-feasibility` |
| 图 9 | `fig-analytic-recovery` |
| 图 10 | `fig-cross-method` |
| 图 S1 | `fig-methods-analytic` |

## 方法编号

M1 高斯 SDF；M2 周期 B 样条；M3 局部二次拟合；M4 面积积分不变量；M5 局部圆拟合。

## 许可

代码仅用于非商业研究。ACDC 与 QUBIQ 数据分别遵循其原始许可（CC BY-NC-SA 4.0 等）。
