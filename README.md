# GenerateStru

锂离子固态电解质结构生成与性质计算。

## 1. 整体做什么

给定 base 材料和目标化学式，流程会：

1. 在 base 结构上做取代、空位或间隙操作，生成候选结构
2. 用 MLIP 做单点能筛选和结构弛豫
3. 输出最优结构、候选排名和目标级摘要
4. 可选计算性质：
   - 气相稳定性：O₂ / CO₂ / H₂O 气氛分解
   - 电化学稳定窗口
   - 形成能与相稳定性（MP 凸包）
   - 弹性常数 C_ij、体模量 B、剪切模量 G、杨氏模量 E、泊松比 ν
   - MSD、扩散系数 D、离子电导率 σ（NVT/NPT/NVE）

主要入口是 `main/batch_generate.py`。单结构、多结构、只算性质都走同一个 profile JSON。

---

## 2. 安装环境

要求 Python 3.10。

### 主环境

```bash
uv venv .venv --python 3.10
uv pip install --python .venv/bin/python \
  --index-strategy unsafe-best-match -r requirements.txt
```

不用 uv 时：

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### 可选：MACE 环境

MACE 的 e3nn 版本和 MatterSim 冲突，单独建环境：

```bash
uv venv .venv-mace --python 3.10
uv pip install --python .venv-mace/bin/python \
  --index-strategy unsafe-best-match -r requirements-mace.txt
```

### 可选：GRACE GPU 环境

```bash
uv venv .venv-grace --python 3.10
uv pip install --python .venv-grace/bin/python -r requirements-grace-gpu.txt
```

### Materials Project API key

气相/EC/形成能/相稳定性需要 MP 数据。在项目根目录创建 `.env`：

```bash
MP_API_KEY=your_mp_api_key
```

`.env` 已被 `.gitignore` 忽略。

### 模型权重

默认使用 `models/` 下的本地权重：

| MLIP | 默认模型 |
|---|---|
| `mattersim` | `models/mattersim-v1.0.0-1M.pth` |
| `mace` | `models/mace-mpa-0-medium.model` |
| `chgnet` | 包内置 CHGNet 0.3.0 |
| `orb` | `models/orb-v3-direct-20-omat-20250404.ckpt` |
| `sevenn` | 包内置 7net-0 |
| `grace` | GRACE-2L-OMAT-large-ft-AM，可传本地 `.tar.gz` |
| `none` | 只生成结构，不做 MLIP 筛选/弛豫 |

`main/mlip_env.py` 会自动切换到 MACE / GRACE 对应的 Python 环境。

---

## 3. 文件说明

```text
main/
├─ batch_generate.py          # 主入口：单/多结构生成 + 性质计算
├─ task_worker.py             # 每个 task 一个子进程，复用 MLIP，顺序跑 stages
├─ generate_stru.py           # 单目标结构生成引擎（worker 内执行单个 stage）
├─ generation_params.py       # 参数 schema、默认值、CLI 定义
├─ potentials.py              # MLIP 后端统一接口、模型别名和校验
├─ mlip_env.py                # 按 MLIP 切换 Python 解释器
├─ basestru/                  # 本地 base CIF
└─ property_calculation/
   ├─ property_common.py      # 共用：读 CIF(去氧化态) → MLIP 弛豫+能量 → 规范 JSON
   ├─ ec_window.py            # 电化学窗口
   ├─ gas_stability.py        # O2/CO2/H2O 反应路径与反应能
   ├─ thermo_stability.py     # 形成能 + 凸包相稳定性
   ├─ elastic.py              # C_ij / B / G / E / ν
   ├─ msd.py                  # MSD / D / 离子电导率
   ├─ run_property.py         # 单材料入口：确定一个 CIF 后算所选性质
   ├─ property_jobs.py        # 批处理：逐性质任务、指纹、状态和汇总
   └─ property_worker.py      # 批处理：按性质整批执行，复用 calculator
```

每个性质脚本的输入都只有一个 CIF，可单独运行：

```bash
.venv/bin/python main/property_calculation/elastic.py --structure my.cif [--mlip chgnet] [--output-dir out/]
```

统一流程：读 CIF 并去掉氧化态 → 用所选 MLIP（默认 CHGNet）弛豫晶胞和原子 → 计算 MLIP 能量 → 计算性质。目标相能量总是由性质 MLIP 重新计算，不读取结构生成阶段的能量。

其它目录：

| 路径 | 作用 |
|---|---|
| `profiles/` | 批量运行 profile JSONC |
| `formula/` | 目标/base TSV 清单 |
| `models/` | MLIP 权重 |
| `output/` | 运行结果（gitignore） |

---

## 4. 运行命令

### 4.1 三种模式

以下 profile 文件名是示例，保存成实际 JSON/JSONC 后运行即可。

#### 1）只生成结构

profile 不包含 `properties`（或 `properties_only: false` 且 `properties` 为空）：

```json
{
  "output_root": "output/generate",
  "tasks": [
    {"formula": "Li5.7PS4.7Cl1.3", "base": "Li6PS5Cl"}
  ],
  "defaults": {
    "n_candidates": 200,
    "n_relax": 10,
    "fmax": 0.05,
    "mlip": "mattersim",
    "model": "mattersim-1m"
  }
}
```

```bash
.venv/bin/python main/batch_generate.py --profile generate.json
```

已有的 `profiles/LPSC-exp.jsonc` 本身就是只生成结构的 profile：

```bash
.venv/bin/python main/batch_generate.py --profile profiles/LPSC-exp.jsonc
```

#### 2）只计算性质

单个材料，按化学式：

```bash
.venv/bin/python main/property_calculation/run_property.py \
  --formula Li6PS5Cl \
  --properties thermodynamic_stability mechanical_properties
```

单个材料，按 CIF：

```bash
.venv/bin/python main/property_calculation/run_property.py \
  --structure my.cif \
  --properties gas_stability \
  --gases O2 CO2
```

批量或前端使用 `properties_only: true`：

```json
{
  "output_root": "output/property-only",
  "properties_only": true,
  "tasks": [
    {"formula": "Li6PS5Cl"}
  ],
  "properties": {
    "targets": {
      "thermodynamic_stability": true,
      "mechanical_properties": true
    }
  }
}
```

```bash
.venv/bin/python main/batch_generate.py --profile property_only.json
```

#### 3）生成结构并计算性质

`properties_only: false`，同时提供 `properties`：

```json
{
  "output_root": "output/generate-with-properties",
  "tasks": [
    {"formula": "Li5.7PS4.7Cl1.3", "base": "Li6PS5Cl"}
  ],
  "defaults": {
    "n_candidates": 200,
    "n_relax": 10,
    "fmax": 0.05,
    "mlip": "mattersim"
  },
  "properties_only": false,
  "properties": {
    "targets": {
      "gas_stability": ["O2", "CO2"],
      "thermodynamic_stability": true,
      "mechanical_properties": true
    },
    "conditions": {
      "gas_temperature": 300,
      "property_mlip": "chgnet"
    }
  }
}
```

```bash
.venv/bin/python main/batch_generate.py --profile generate_with_properties.json
```

也可以把性质配置单独放一个文件：

```bash
.venv/bin/python main/batch_generate.py \
  --profile profiles/LPSC-exp.jsonc \
  --property-config properties.json
```

#### 组成操作类型

批量入口会自动规划 `substitute`（默认）、`vacancy` 和 `interstitial` 阶段。
空位和间隙只操作非补偿元素；Li 按阶段目标组成独立补偿，不再要求所有元素都满足
1:1 取代。候选生成后会检查实际原子数，`candidates_meta.json` 记录操作类型、
位点策略、插入位置，以及每个删除位置的元素。骨架阳离子不回退到 Li 位点。

多阶段近似会为整条路径选择共同的预算内倍数，并把实际整数组成传给下一阶段。
`summary.json` 的 `target_formula` 保留用户请求，`executed_target_formula` 记录实际执行
组成，`requested_target_deviation` 记录相对原目标的偏差。原子预算同时约束操作前
基胞和操作后结构，移除原子不能用来绕过预算。

单阶段引擎也可以显式指定操作，例如：

```bash
.venv/bin/python main/generate_stru.py \
  --base-formula Li2ZrCl6 --target-formula Li0ZrCl4 \
  --operation-kind vacancy --operation-element Cl \
  --base-structure base.cif --mlip none
```

间隙原子的默认距离阈值仍是 `min_distance`；可用
`interstitial_min_distances: {"O": 1.0, "P": 1.4}` 按元素覆盖。这里给出的是
几何阈值，不是适用于所有体系的化学默认值。

对同时含 P/O 的 P 间隙阶段，`summary.json` 会输出 `po4_coordination` 和
`coordination_validated`，检查 P 周围是否有四个 O（几何阈值 2.2 Å）。
`geometry-void` 只产生组成与几何间距合格的候选，不证明 P/O 骨架合理；检查未通过时
需要更换含目标骨架的基体或专门的位点策略。电荷校验容差与组成、整数化容差分开。

### 4.2 批量或单结构生成

`main/batch_generate.py` 读取 profile JSON。单结构就是 `tasks` 只有一项。

```bash
.venv/bin/python main/batch_generate.py \
  --profile profiles/LPSC-exp.jsonc
```

最小单结构 profile：

```json
{
  "output_root": "output/single",
  "tasks": [
    {"formula": "Li5.7PS4.7Cl1.3", "base": "Li6PS5Cl"}
  ],
  "defaults": {
    "n_candidates": 200,
    "n_relax": 10,
    "fmax": 0.05,
    "mlip": "mattersim",
    "model": "mattersim-1m",
    "device": "auto"
  }
}
```

常用选项：

```bash
# 只规划，不执行
.venv/bin/python main/batch_generate.py --profile run.json --dry-run

# 只跑指定目标 / 前 N 个
.venv/bin/python main/batch_generate.py --profile run.json --only Li5.7PS4.7Cl1.3
.venv/bin/python main/batch_generate.py --profile run.json --limit 1
```

base CIF 的解析顺序为：任务显式 `base_structure` → `main/basestru/`（含运行批次子目录）→ 项目 `output/` → `output_local/` → 当前 `output_root/` 及其中间 stages → Materials Project。显式路径不存在时直接报错，不会静默换成其他多晶型；`--no-mp` 禁止最后的 MP 回退。首阶段使用解析出的同一个 CIF，多阶段后续阶段使用上一阶段的 `best_structure.cif`。

显式 base 示例：

```json
{
  "tasks": [
    {
      "formula": "Li5.7PS4.7Cl1.3",
      "base": "Li6PS5Cl",
      "base_structure": "structures/my_Li6PS5Cl.cif"
    }
  ]
}
```

### 4.3 结构 + 性质

在 profile 里加 `properties`：

```json
{
  "tasks": [{"formula": "Li5.7PS4.7Cl1.3", "base": "Li6PS5Cl"}],
  "output_root": "output/with-properties",
  "properties": {
    "targets": {
      "gas_stability": ["O2", "CO2"],
      "electrochemical_window": false,
      "thermodynamic_stability": true,
      "ionic_conductivity": false,
      "mechanical_properties": true
    },
    "conditions": {
      "gas_temperature": 300,
      "gas_pressures": {"O2": 0.21, "CO2": 0.0004, "H2O": 0.03},
      "msd_temperature": 600,
      "msd_steps": 50000,
      "msd_ensemble": "nvt",
      "property_mlip": "chgnet"
    }
  },
  "properties_only": false
}
```

- `thermo` 一次输出 `formation_energy_eV_per_atom` 和 `e_above_hull_eV_per_atom`
- `ionic_conductivity` 输出扩散系数 D 和电导率 σ
- `youngs_modulus` 输出 C_ij、B、G、E、ν
- 批处理只计算 `properties.targets` 中的目标结构性质；base 或其他已有 CIF 请用 `run_property.py --structure` 单独计算

### 4.4 只算性质，不生成结构

```json
{
  "output_root": "output/property-only",
  "properties_only": true,
  "tasks": [
    {"formula": "Li6PS5Cl"}
  ],
  "properties": {
    "targets": {"thermodynamic_stability": true, "mechanical_properties": true}
  }
}
```

前端“只算性质”模式只有一个输入框：填化学式，或上传/填写 CIF 路径，二选一。
后端对应的 CIF 请求示例：

```json
{
  "output_root": "output/property-only",
  "properties_only": true,
  "tasks": [
    {"formula": "Li6PS5Cl", "structure": "uploads/Li6PS5Cl.cif"}
  ],
  "properties": {"targets": {"thermodynamic_stability": true}}
}
```

base 或其他已有 CIF 的单独性质计算：

```bash
.venv/bin/python main/property_calculation/run_property.py \
  --structure Li6PS5Cl.cif \
  --properties thermodynamic_stability mechanical_properties
```

批处理只调度 `properties.targets`。旧 profile 中的 `properties.bases`、顶层 `bases` 和 `--base-properties` 已移除；请删除这些配置并改用上述单 CIF 入口。

### 4.5 单目标引擎

一般不需要直接调用，`batch_generate.py` 会调用它：

```bash
.venv/bin/python main/generate_stru.py \
  --target-formula Li5.5PS4.5Cl1.5 \
  --base-formula Li6PS5Cl \
  --mlip mattersim \
  --output output/test
```

### 4.6 单材料性质

按化学式（MP / 本地生成结果）：

```bash
.venv/bin/python main/property_calculation/run_property.py \
  --formula Li6PS5Cl \
  --properties thermodynamic_stability mechanical_properties
```

按 CIF 算气相：

```bash
.venv/bin/python main/property_calculation/run_property.py \
  --structure my.cif --properties o2 co2 --gas-temperature 300
```

按 CIF 算 MSD（单性质时 `--` 之后的参数原样传给该性质脚本）：

```bash
.venv/bin/python main/property_calculation/run_property.py \
  --structure my.cif --properties msd \
  -- --temperature 700 --steps 100000 --supercell 2 2 2
```

MSD 默认采样 50 ps、平衡 2 ps，并自动扩胞到每边 ≥ 10 Å（`--supercell` 可覆盖）。σ 是 MD 温度下的值，不是室温值。CPU 上单个材料可能需要十几小时，建议用 GPU（`--device cuda`）。

MLIP：所有性质共用一个，默认 **CHGNet**（`--mlip mace` 等切换）；结构生成默认 **MatterSim**，两者独立。

---

## 5. 输出结构

```text
<output_root>/
├─ plan.csv
├─ progress.csv
├─ run.log
├─ run_raw/
├─ <formula>/
│  ├─ best_structure.cif
│  ├─ ranking.csv
│  ├─ summary.json
│  ├─ candidates/
│  └─ relaxed/
└─ property/
   ├─ <formula>/<property>/
   │  ├─ <property>.json        # 实际结果文件名见下表
   │  ├─ status.json
   │  └─ run.log
   ├─ _runs/                    # 每次批处理的性质执行清单和 worker 日志
   ├─ property_progress.csv
   └─ property_summary.csv / property_summary.json
```

说明：

- `ranking.csv`：候选级单点能、弛豫能量、收敛状态和 fingerprint
- `summary.json`：目标级最优结构、最低能量、MLIP 信息
- `progress.csv`：结构生成/结构准备的任务级状态和统计
- `property/property_progress.csv`：从 `property/` 下全部 `status.json` 重建的逐性质进度；使用 `--only` 或 `--limit` 时也不会丢掉其他历史记录
- `property/property_summary.csv`、`.json`：仅汇总有效成功结果的科学数据及各性质状态
- `result.json`：**后端读取入口**，见下节
- 不再生成 `results.json`、`screening.csv`、`wyckoff_report.json`、`summary.log`

### 5.0 后端接口：result.json

`batch_generate.py` 结束时在 `<output_root>/result.json` 写出本次运行的全部关键结果；进程退出码与其 `status` 一致（`ok` → 0，`error` → 1）。路径均相对 `output_root`。

```json
{
  "status": "ok | error",
  "result": {
    "output_root": "/abs/path/output/xxx",
    "run_log": "run.log",
    "run_log_tail": "run.log 最后 200 行",
    "tasks": [
      {
        "target_formula": "Li5.7PS4.7Cl1.3",
        "base_formula": "Li6PS5Cl",
        "status": "ok",
        "error": "",
        "log": "run_raw/Li5.7PS4.7Cl1.3_task.log",
        "best_structure_cif": "Li5.7PS4.7Cl1.3/best_structure.cif",
        "energy_eV": -557.98,
        "converged": true,
        "num_atoms": 127,
        "properties": {
          "elastic": {
            "status": "ok", "error": "",
            "result_json": "property/Li5.7PS4.7Cl1.3/elastic/elastic.json",
            "log": "property/Li5.7PS4.7Cl1.3/elastic/run.log",
            "result": {"...": "与 elastic.json 中 result 相同"}
          }
        }
      },
      {"target_formula": "Li3PS4", "base_formula": "XyZ9", "status": "error",
       "error": "base/target 含不支持的元素 ...", "log": null}
    ]
  }
}
```

- 失败目标没有 `best_structure_cif`、`energy_eV`、`converged`、`num_atoms`
- 只算性质模式不做结构生成，`energy_eV`、`converged` 为 `null`
- `energy_eV` 是结构生成 MLIP 的总能量；性质 MLIP 重算的能量在各性质 `result.energy_per_atom_eV`
- 没选性质时没有 `properties` 字段

### 5.1 逐性质状态与日志

每个材料、每个性质都有独立目录，不依赖结构任务状态判断性质是否成功。`status.json` 包含：

- `status`：`pending`、`running`、`done` 或 `failed`
- `structure`、`structure_fingerprint`：输入 CIF 及结构/能量来源指纹
- `config`、`config_fingerprint`：唯一可读的有效参数记录及配置指纹，不包含 MP API key
- `result_file` 指向唯一的科学结果；状态文件不再重复保存 `arguments` 或 `result`
- `started_at`、`finished_at`、`return_code`、`error`
- `result_file`、`run_log`

性质目录中的 `run.log` 保存该性质的完整标准输出和错误输出，包括其子进程输出；顶层 `run.log` 只记录性质调度及完成/失败摘要。结果文件与图表为：

| 性质 | 结果文件 | 图表 / 数据 |
|---|---|---|
| 气相稳定性 | `gas_stability.json` | `gas_stability_<f>_reaction.png`（反应路径）、`gas_stability_<f>_energy.png`（反应能） |
| 热力学稳定性 | `thermo_stability.json` | `thermo_stability_<f>_summary.png` |
| 电化学窗口 | `ec_window.json` | `ec_window_<f>.png`、`ec_window_<f>.dat` |
| 弹性 | `elastic.json` | `elastic_<f>_properties.png`（多晶性质）、`elastic_<f>_cij.png`（C_ij 矩阵） |
| MSD | `msd.json` | `msd_<f>.png` |

所有结果 JSON 采用同一外层结构，供前端读取：

```json
{"status": "ok", "result": {
  "property": "elastic", "formula": "Li3PS4",
  "structure": {"input_file": "...", "relaxed_file": "relaxed.cif", "num_atoms": 32},
  "calculator": {"mlip": "chgnet", "model": "default", "device": "cpu"},
  "relax": {...}, "energy_per_atom_eV": -4.63,
  "...性质数值...": "...",
  "tables": {"<name>": {"columns": [...], "rows": [[...]]}},
  "curve_data": {...},
  "files": {"<name>": "相对本目录的文件名"}
}}
```

失败时为 `{"status": "error", "property": "...", "error": "..."}`。`tables` 与图片中的表格内容相同，前端可直接渲染；EC 窗口和 MSD 的 `curve_data` 是绘图所用的曲线数据。

气相每种气体给出 `reaction`（每 1 个目标化学式配平）和 `energies`：`per_mixture_atom`（eV/atom 与 kJ/mol）、`per_gas_molecule`、`per_formula_unit`、`per_cell`（CIF 中全部原子）。

气相 `status.json` 的 `gases` 分别记录 O₂、CO₂、H₂O 的 `status/error`；只有全部请求气体成功，整体才是 `done`，否则下次 `--resume` 整体重算。EC 的 `no_window` 和 MSD 的非扩散结论是已完成的科学结果，不属于执行失败。只要本次请求的一项目标性质失败，批处理最终就返回非零，但保留其他成功结果。历史 `property/_bases` 文件不会被删除，但不会进入新汇总。

### 5.2 只补算失败或缺失性质

使用同一个 `output_root`、同一个 profile 和 `--resume`：

```bash
.venv/bin/python main/batch_generate.py \
  --profile generate_with_properties.json --resume
```

`--resume` 同时控制结构任务和性质任务。性质只有在 `status=done`、结构与配置指纹均未变化且结果 JSON 完整有效时才跳过；失败、缺失、指纹变化或结果损坏都会重算。改变温度、压力、模型等配置会使旧性质结果失效。

即使前次结构生成已成功，也可用原 profile 加 `--resume` 单独补性质；结构结果和性质状态分别判断。若需显式强制全部重算，则去掉 `--resume`。

性质按类别整批执行，同一批只初始化一次 calculator。所有性质共用一个 MLIP，默认 CHGNet：

```json
{"properties": {"conditions": {"property_mlip": "mace"}}}
```

CLI 对应 `--property-mlip`；`--property-no-relax` 跳过性质前的 MLIP 弛豫。结构生成的 `--mlip` 不影响性质 MLIP。旧配置中的 `elastic_mlip` / `msd_mlip` 仍可识别（二者须相同）；`gas_energy_source`、`thermo_energy_source`、`plots` 已移除并被忽略。
