# GenerateStru

面向锂离子固态电解质的结构生成与弛豫流程。给定一个基体结构和目标化学式，自动完成
**元素取代、电荷补偿、间隙位点搜索、MLIP（默认 MatterSim）单点能筛选和批量弛豫**，并按能量输出候选结构。

核心入口是 `main/generate_stru.py`：只需要**目标化学式**和**base 材料**（CIF 或化学式），
host/dopant/补偿元素会从组成变化自动推断，不需要批量清单或 profile。

**结构生成入口**

| 文件 | 作用 |
| --- | --- |
| `main/generate_stru.py` | 单目标结构生成入口。给目标化学式 + base 材料即可生成并排序候选。 |
| `main/batch_generate.py` | 结构生成的可选批量/多阶段编排工具；需要批量清单或 profile 时才使用。 |

**共享支撑模块**（不是可执行入口，被结构生成、结构有序化和测试共同依赖）

| 文件 | 作用 |
| --- | --- |
| `main/generation_params.py` | 参数模型和 argparse 定义；`generate_stru.py` 的 CLI 参数由它生成。 |
| `main/potentials.py` | MLIP 后端统一接口（MatterSim / MACE / CHGNet / SevenNet / GRACE / Orb）。 |
| `main/mlip_env.py` | 按 MLIP 后端切换对应 Python 解释器。 |

数据目录：`main/basestru/` 存放本地基体 CIF。

其他功能按目录分类：

| 目录/文件 | 作用 |
| --- | --- |
| `main/structure_ordering/order_stru.py` | 无序→有序结构搜索（含可选的 MLIP 筛选/弛豫）。 |
| `main/property_calculation/water_stability.py` | 材料在 O2 / CO2 / H2O 气氛中的热力学稳定性计算。 |
| `main/summarize_results.py` | 批量运行结果汇总（候选、筛选、弛豫、收敛、最低能量）。 |
| `main/test_mlips.py` | MLIP 后端 CPU/GPU 冒烟测试。 |

---

## 1. 工作流概览

```text
目标化学式 + base 材料（CIF 或化学式）
        │
        ▼
generate_stru.py
  ├─ 推断 base 化学式
  ├─ 从 base→target 组成变化推断 host / dopant / 补偿元素
  ├─ 解析基体结构（本地 CIF、basestru 或 Materials Project）
  ├─ 约化到 primitive / 保持给定胞
  ├─ 规划超胞，使目标组成可以整数化
  ├─ 计算取代数、掺杂数和补偿数
  ├─ Wyckoff 分析 + 几何间隙位点搜索
  ├─ 生成候选构型（可断点续跑）
  ├─ MLIP 单点能筛选
  ├─ 前 N 名候选批量弛豫
  └─ 按弛豫能量排序，输出 CIF/CSV/JSON
        │
        ▼
output/<target formula>/
  ├─ best_structure.cif
  ├─ ranking.csv
  ├─ summary.json
  └─ results.json
```

需要一次跑很多目标或多阶段取代时，再用可选的 `batch_generate.py`。

---

## 2. 环境安装

要求 Python 3.10–3.12（`pymatgen 2024.10.29` 不支持 3.13）。

### 使用 uv（推荐）

项目已提供 `pyproject.toml` 和 `uv.lock`：

```bash
uv sync --frozen
```

`uv sync` 会根据锁文件创建 `.venv/` 并安装完全一致的依赖。`.venv/` 已在
`.gitignore` 中，不要提交或跨机器拷贝；到服务器后重新执行 `uv sync` 即可。

### 使用 pip

```bash
python -m pip install -r requirements.txt
```

MatterSim 使用 PyTorch。锁文件中的 `torch==2.6.0+cu118` 是 CUDA 11.8 轮子，
没有 GPU 的机器也可以安装并运行，`--device auto` 会自动回退到 CPU。

### 模型文件

默认模型路径：

```text
models/mattersim-v1.0.0-1M.pth
```

也可以通过环境变量或命令行指定：

```bash
export MATTERSIM_MODEL=/path/to/mattersim-v1.0.0-1M.pth
# 或
python main/generate_stru.py ... --model /path/to/model.pth
```

模型权重通过 Git LFS 跟踪（见 `.gitattributes`）。克隆前安装 Git LFS；
如果 `git clone` 后没有自动拉取权重，执行 `git lfs pull`。`.pth` 仍通过
pickle 加载，只应使用可信来源的权重。

### 多 MLIP 后端

一次任务只使用一个 MLIP，默认 `mattersim`。各后端的环境位置：

```text
.venv/        mattersim / chgnet / sevenn / grace(CPU) / orb
.venv-mace/   mace（e3nn==0.4.4，不能与 MatterSim 共用环境）
.venv-grace/  grace GPU（TF CUDA 12.5；可选）
```

Orb 已合并进主 `.venv`；直接执行 `uv sync` 即可安装，不再需要 `.venv-orb`。

`uv sync` 会创建/更新主 `.venv`；另外两个环境依赖冲突，不能由同一个
`uv sync` 一并安装，需要手动创建：

```bash
# 1) 主环境：uv sync 会创建 .venv 并安装主依赖
uv sync --frozen

# 2) MACE：e3nn==0.4.4，不能与 MatterSim 共用
uv venv .venv-mace --python 3.10
uv pip install --python .venv-mace/bin/python \
  --index-strategy unsafe-best-match -r requirements-mace.txt

# 3) GRACE GPU：TensorFlow CUDA 12.5 / cuDNN 9，可选
uv venv .venv-grace --python 3.10
uv pip install --python .venv-grace/bin/python -r requirements-grace-gpu.txt
```

如果只跑 CPU，不需要 `.venv-grace`；GRACE 会回退主 `.venv` 的 TF CPU。
`generate_stru.py`、`structure_ordering/order_stru.py` 会在启动时按 `--mlip` 自动切换解释器；
`batch_generate.py` 也会为每个子任务选择对应解释器。`--model` 使用通用简称选择具体权重，也可传已存在的权重文件：

```text
--model default          后端默认（MatterSim 默认 1M）
--model mattersim-1m     MatterSim 1M
--model mattersim-5m     MatterSim 5M
--model mace-mpa-0       MACE-MPA-0 medium（默认 MACE 模型）
--model chgnet-0.3.0     CHGNet 0.3.0
--model chgnet-0.2.0     CHGNet 0.2.0
--model sevennet-0       SevenNet 7net-0
--model grace-default   GRACE 默认
--model orb-v3           Orb-v3-direct-20-omat
```

默认模型：

```text
--mlip mattersim  models/mattersim-v1.0.0-1M.pth（本地默认；5M 权重也可用）
--mlip chgnet     CHGNet 0.3.0（models/chgnet_0.3.0_e29f68s314m37.pth.tar）
--mlip sevenn     7net-0（包内置，MPtrj 训练）
--mlip mace       MACE-MPA-0 medium（优先 models/mace-mpa-0-medium.model，否则首次使用下载）
--mlip grace      GRACE-2L-OMAT-large-ft-AM（本地 .tar.gz 或首次使用下载）
--mlip orb        Orb-v3-direct-20-omat（优先 models/orb-v3-direct-20-omat-20250404.ckpt）
--mlip none       不做 ML 计算，只生成候选结构
```

#### MLIP 可用性实测

2026-11-04 在 CPU 上实测。base 为 `main/basestru/Li6PS5Cl.cif`，
目标为 `Li6PS4ClO`（S→O），生成 3 个候选，单点筛选后弛豫 Top-1，
弛豫步数 5。目标胞为 13 原子。绝对能量不可跨模型比较，短步数下部分结构
未必收敛，收敛标记见各后端 `summary.json`。

| 后端 | 环境 | 依赖版本 | 默认模型 | 候选/筛选/弛豫 | 最低 E/atom | 耗时 |
|---|---|---|---|---|---|---|
| `mattersim` | `.venv` | mattersim 1.1.2 / torch 2.6.0+cu118 | MatterSim 1M | 3/3/1 | -4.221294 | 6.65 s |
| `chgnet` | `.venv` | chgnet 0.3.8 | CHGNet 0.3.0 | 3/3/1 | -4.586296 | 7.69 s |
| `sevenn` | `.venv` | sevenn 0.13.0 | 7net-0 (MPtrj) | 3/3/1 | -4.270026 | 11.43 s |
| `grace` | `.venv` | tensorpotential 0.6.2.1 | GRACE-2L-OMAT-large-ft-AM | 3/3/1 | -4.312777 | 64.64 s |
| `mace` | `.venv-mace` | mace-torch 0.3.16 / torch 2.2.1+cu118 | MACE-MPA-0 medium | 3/3/1 | -4.237345 | 9.35 s |
| `orb` | `.venv` | orb-models 0.5.5 / torch 2.6.0+cu118 | Orb-v3-direct-20-omat | 3/3/1 | -4.314583 | 20.18 s |

#### MLIP CPU/GPU 测试

```bash
# CPU 冒烟测试
uv run main/test_mlips.py --device cpu

# GPU 测试（服务器上执行；--relax-steps 可选）
uv run main/test_mlips.py --device cuda --relax-steps 2
```

默认测试完整的掺杂流程：

```text
base   main/basestru/Li6PS5Cl.cif
target Li6PS4ClO
host   S -> dopant O
生成 3 个候选 -> 单点能筛选 -> 取 Top-1 做弛豫
```

结果写到 `output/testgpu/`：

- `summary.csv` / `summary.json`：各后端汇总
- `<backend>/summary.json`、`best_structure.cif`、`ranking.csv`
- `logs/<backend>.log`：完整运行日志

#### GRACE GPU 环境（可选）

GRACE 使用 TensorFlow，和主环境的 PyTorch CUDA 11.8 栈不是同一套 CUDA。
主 `.venv` 的 TensorFlow 2.20 需要 CUDA 12.5 + cuDNN 9；直接在主环境里让
GRACE 用 GPU 容易触发 `DNN library initialization failed`。因此：

- `--device auto` / `--device cpu`：GRACE 强制走 CPU，稳定但较慢
- `--device cuda`：需要可选的 `.venv-grace`，并使用 CUDA 12 版 TensorFlow

```bash
uv venv .venv-grace --python 3.10
uv pip install --python .venv-grace/bin/python -r requirements-grace-gpu.txt
```

`mlip_env.py` 会自动优先使用 `.venv-grace`；目录不存在时回退到主 `.venv`。
服务器驱动需要支持 CUDA 12.5；如果只有 CUDA 11.8 驱动，GRACE 建议保持 CPU。

说明：

- `mace` 默认已切换为 MACE-MPA-0 medium；旧的 MACE-MP-0 small 权重仍在
  `models/2023-12-10-mace-128-L0_energy_epoch-249.model`，但不再作为默认。
- `grace` 首次加载包含 TensorFlow/XLA 初始化，明显慢于后续单点计算；
  `auto/cpu` 走 TensorFlow CPU，`cuda` 才启用 TF GPU。GPU 建议使用
  可选的 `.venv-grace`，否则主环境可能因 CUDA/cuDNN 版本不匹配报
  `DNN library initialization failed`。
- `orb` 使用主 `.venv`；默认加载
  `models/orb-v3-direct-20-omat-20250404.ckpt`，缺失时才尝试下载。
- `mattersim` 的 5M 权重为 `models/mattersim-v1.0.0-5M.pth`，用 `--model mattersim-5m` 选择。

---

## 3. 目录约定

```text
GenerateStru/
├── pyproject.toml
├── uv.lock
├── requirements.txt
├── formula/                 # 输入化学式清单（TSV 格式）
├── profiles/                # 项目配置（JSON）
├── models/                  # MLIP 权重（Git LFS）
├── main/
│   ├── generate_stru.py     # 单目标结构生成入口
│   ├── batch_generate.py    # 批量/多阶段结构生成
│   ├── generation_params.py # 用户参数统一定义
│   ├── potentials.py        # MLIP 后端接口（MatterSim / MACE / CHGNet / SevenNet / GRACE / Orb）
│   ├── mlip_env.py          # MLIP 解释器选择
│   ├── structure_ordering/  # 无序→有序结构搜索
│   ├── property_calculation/ # 性质计算（气氛稳定性）
│   ├── summarize_results.py # 批量结果汇总
│   ├── test_mlips.py        # MLIP 冒烟测试
│   └── basestru/            # 本地基体 CIF
└── output/                  # 结果
```

---

## 4. 输入格式

### 4.1 化学式清单（仅批量模式）

> 单目标直接使用 `generate_stru.py --target-formula ... --base-structure ...`，
> 不需要下面的 TSV/profile。只有可选的 `batch_generate.py` 才读取化学式清单。

文件扩展名可以是 `.csv`，但当前按 **Tab 分隔**读取，列名固定为：

任务以**目标化学式**作为唯一追踪键，`progress.csv`、日志文件名、`--only` 和
`--resume` 都使用化学式。

| 列 | 必填 | 说明 |
| --- | --- | --- |
| `化学式` | 是 | 目标化学式，例如 `Li5.7PS4.7Cl1.3` |
| `base` | 是 | 母体化学式，例如 `Li6PS5Cl` |
| `推荐化学式` | 否 | 配合 `--use-recommended` 使用，非空时优先于 `化学式` |

最小示例：

```text
化学式	base
Li5.7PS4.7Cl1.3	Li6PS5Cl
Li5.5PS4.5Cl1.5	Li6PS5Cl
```

旧的 `ID` 列仍可保留，但会被忽略。化学式必须唯一；重复行默认只保留第一次出现，
使用 `--keep-duplicates` 会直接报错。

化学式支持小数下标和括号，例如 `Li10Ge(PS6)2`、`Li9.54Si1.74P1.44S11.7Br0.3`。

### 4.2 通用 profile

`profiles/default.json` 现在是**完整可调参数模板**，实际用户通常只需要改这一份文件。
profile 支持 `//` 和 `/* */` 注释（JSONC），可以直接在字段后写说明。所有运行默认值
都放在 `defaults` 中：

```json
{
  "input": "formula/LPSC-exp.tsv",
  "output_root": "output/LPSC-exp",
  "log": null,
  "require_local_base": false,
  "label": null,
  "defaults": {
    "n_candidates": 200,
    "n_relax": 10,
    "fmax": 0.05,
    "relax_steps": 1000,
    "relax_optimizer": "FIRE",
    "relax_cell": true,
    "mlip": "mattersim",
    "model": null,
    "device": "auto",
    "seed": 1234,
    "no_mp": false,
    "host_site_filter": null,
    "s_halogen_filter": "free-anion-prefer",
    "host_wyckoff": null,
    "host_framework_element": "P,Si,Ge,Sn,As,Sb",
    "host_framework_cutoff": 3.0,
    "substitution_sampler": "random",
    "max_supercell_atoms": 2000,
    "min_formula_units": 0,
    "allow_stoichiometry_approximation": true,
    "stoichiometry_tolerance": 0.03,
    "n_samples": 30000,
    "min_distance": 1.8,
    "min_site_site_distance": 2.0,
    "candidate_pool_size": 200,
    "screen_batch_size": 8,
    "relax_natoms_per_batch": 128,
    "relax_chunk_size": 4,
    "relax_timeout": 0.0,
    "use_basestru": true,
    "basestru_dir": null
  }
}
```

批量级字段：

| 字段 | 说明 |
| --- | --- |
| `input` | TSV 输入清单，相对项目根目录 |
| `tasks` | 内联任务列表，每项为 `{"formula": "...", "base": "..."}`；提供后可省略 `input` |
| `output_root` | 输出根目录，相对项目根目录 |
| `log` | 实时日志路径；`null` 表示使用 `<output_root>/run.log` |
| `require_local_base` | 父体必须来自本地 CIF 或同批次已生成任务 |
| `label` | 只运行指定 base 化学式；`null` 表示不过滤 |

`defaults` 字段：

| 分组 | 字段 |
| --- | --- |
| 候选与筛选 | `n_candidates`、`n_relax`、`adaptive_budget` |
| 弛豫 | `fmax`、`relax_steps`、`relax_optimizer`、`relax_cell`、`relax_timeout`、`screen_batch_size`、`relax_natoms_per_batch`、`relax_chunk_size` |
| MLIP | `mlip`、`model`、`device` |
| 超胞/组成 | `max_supercell_atoms`、`min_formula_units`、`allow_stoichiometry_approximation`、`stoichiometry_tolerance` |
| 位点选择 | `host_wyckoff`、`host_site_filter`、`s_halogen_filter`、`host_framework_element`、`host_framework_cutoff`、`substitution_sampler` |
| 间隙采样 | `n_samples`、`min_distance`、`min_site_site_distance`、`candidate_pool_size` |
| 基体/随机 | `use_basestru`、`basestru_dir`、`seed` |
| 其他 | `no_mp` |

注意：

- `host_wyckoff` 是全局参数，会传给每个阶段；多阶段中不同 host 元素可能不适用。
- `scaling`、`keep_cell`、`supercell_multiplier` 由批量规划器自动管理，不放在 profile。
- `host`、`dopant` 由规划器推断；`target_formula`、`base_formula` 来自 `input` 或 profile 的 `tasks`。
- `tasks` 与 `input` 同时存在时，命令行显式 `--csv` 优先，否则使用 `tasks`。
- `adaptive_budget` 默认关闭，所有阶段使用固定值；需要按阶段/原子数自动缩放时加 `--adaptive-budget`。
- 命令行参数优先级高于 profile。

只用一个自包含 profile 运行：

```bash
uv run main/batch_generate.py --profile profiles/my_run.json
```

```json
{
  "output_root": "output/my_run",
  "tasks": [
    { "formula": "Li5.7PS4.7Cl1.3", "base": "Li6PS5Cl" },
    { "formula": "Li5.5PS4.5Cl1.5", "base": "Li6PS5Cl" }
  ]
}
```

清单的 `base` 必须是具体母体化学式；profile 里的 `label` 过滤也要与清单中的值一致，否则任务会被过滤掉。

### 4.3 基体来源

`generate_stru.py` 按以下顺序查找基体结构：

1. `--base-structure` 直接指定的文件；
2. `--basestru-dir`（默认 `main/basestru/`）中与 `--base-formula` 匹配的 CIF；
3. Materials Project（需要 `MP_API_KEY`，且未被 `--no-mp` 禁止）。

MP 结果先过滤为与目标化学式元素比例一致的条目，然后优先选择打星号的稳定相
（`is_stable=True`），同一稳定性下按 `energy_above_hull` 从低到高排序。小分子等
特殊体系暂未单独规定选择策略。

本地基体匹配会忽略大小写、空格和部分格式差异。批量模式下还会查找：

```text
output/
output_local/
<profile output_root>/
<profile output_root>/_stages/
```

批量模式下，如果目标等于父体，任务会走 **base-only** 路径：直接复制已有 CIF 作为结果，
不生成候选、不加载 MLIP。

---

## 5. 快速开始

以下命令均在项目根目录执行。

### 5.1 单目标：目标化学式 + base 材料

最简单的用法，不需要批量清单或 profile，也不需要显式写 host/dopant：

```bash
uv run main/generate_stru.py \
  --target-formula Li2InCl5Br \
  --base-structure main/basestru/Li3InCl6.cif
```

- base 化学式会自动从 `--base-structure` 的结构推断。
- 省略 `--host` / `--dopant` 时，按 base→target 的组成变化自动推断；
  上例会得到 `host=Cl`、`dopant=Br`、`compensating=Li`。
- 也可以用 `--base-formula Li3InCl6` 代替 `--base-structure`，
  由 `basestru/` 或 Materials Project 查找 base 结构。
- 如果组成变化不唯一（多个元素同时增减），再显式传 `--host` / `--dopant`。

### 5.2 查看批量规划，不运行

```bash
uv run main/batch_generate.py \
  --profile profiles/default.json \
  --dry-run
```

输出每个任务的父体、阶段数和阶段详情，并写出 `plan.csv`。`--list` 行为类似。

### 5.3 跑全部任务

```bash
uv run main/batch_generate.py \
  --profile profiles/default.json
```

### 5.4 只跑指定任务

```bash
uv run main/batch_generate.py \
  --profile profiles/default.json \
  --only Li5.7PS4.7Cl1.3 Li5.5PS4.5Cl1.5
```

`--only` 接受目标化学式。

### 5.5 断点续跑

```bash
uv run main/batch_generate.py \
  --profile profiles/default.json \
  --only Li5.7PS4.7Cl1.3 \
  --resume
```

`--resume` 读取 `progress.csv`，跳过状态为 `done` / `base_done` 且输出目录仍存在的任务。
`--retry-skipped` 可重试之前被跳过的任务。

每个非 dry-run 运行都会更新 `output_root/progress.csv`；`--dry-run` / `--list`
只写 `plan.csv`，不写 `progress.csv`。`progress.csv` 按目标化学式合并，
`--only` 部分运行不会删除其他任务的历史记录。

### 5.6 CPU 冒烟测试

没有 GPU 时可以用一个小体系验证环境和 MatterSim 是否能跑通：

```bash
uv run main/generate_stru.py \
  --base-formula Li6PS5Cl \
  --target-formula Li6PS4.5Cl1.5 \
  --host S --dopant Cl \
  --base-structure main/basestru/Li6PS5Cl.cif \
  --scaling auto --min-formula-units 0 \
  --n-candidates 2 --n-relax 1 \
  --relax-steps 50 --fmax 0.2 --no-relax-cell \
  --device cpu \
  --output /tmp/stru-cpu-smoke
```

这是 **冒烟测试参数**，不是生产参数：`--no-relax-cell`、`--fmax 0.2` 和
`--relax-steps 50` 只是为了在 CPU 上快速收敛。生产运行应使用 profile 中的默认值，
让晶胞和原子位置一起弛豫到 `fmax=0.05`。

运行成功时，最后会打印 `Summary`，并在 `/tmp/stru-cpu-smoke/` 下生成
`best_structure.cif`、`ranking.csv`、`summary.json` 等文件。

### 5.7 检查/同步基体

```bash
# 报告仍然缺少哪些基体，以及依赖它们的任务
uv run main/batch_generate.py \
  --profile profiles/default.json \
  --check-bases

# 把 output*/<formula>/best_structure.cif 复制到 main/basestru/
uv run main/batch_generate.py \
  --profile profiles/default.json \
  --sync-bases
```

`--sync-bases` 只复制 `basestru/` 中尚不存在的文件，不会覆盖已有基体。

---

## 6. 批量编排器 `batch_generate.py`

### 6.1 任务加载与过滤

1. 按 Tab 读取清单；
2. 用 `--label` 过滤 `base` 化学式；
3. 用 `--only` / `--limit` 过滤任务；
4. 按化学式去重，只保留第一次出现的行；化学式是唯一追踪键，重复行无法单独追踪；
5. 按依赖关系排序：如果某个任务的父体也是本批次的目标，先跑父体任务。

### 6.2 父体选择

对每个目标，`base` 必须是具体母体化学式，规划器只尝试这一个母体。

1. 找到能同时平衡 parent/target 价态的模型；
2. 要求 target 电荷守恒；
3. 找到一条 `host → dopant` 的取代路径；
4. 要求最终 Li 数与 target 一致。

规划器对这条路径做深度优先搜索：每步优先尝试取代量最大的 `host → dopant` 组合，
返回第一条能到达目标且最终 Li 数一致的路径（最多 4 个阶段）。

如果目标组成无法通过「取代 + Li 补偿」得到，任务会被标记为 `skipped` 并记录原因，
不会静默修改目标化学式。

### 6.3 多阶段取代与超胞

目标可能需要多个中间阶段：

```text
parent → intermediate → ... → target
```

关键点是 **整条路径只扩胞一次**：

1. 根据所有阶段的分母计算体积倍数的最小公倍数；
2. 默认 `--min-formula-units 0`，不做额外放大；设置后才乘以整数因子，使超胞至少包含该数量的 f.u.；
3. 阶段 1 用 `--supercell-multiplier` 扩胞；
4. 后续阶段使用 `--scaling 1,1,1 --keep-cell` 保持同一胞大小。

这样每个阶段的组成都能整数化；设置 `--min-formula-units` 后，不同阶段/目标的胞大小还会更一致，能量更可比。若最小精确倍数超过 `--max-supercell-atoms`，批量会改用预算内最大倍数，由引擎做有理逼近并报告组成偏差；偏差超过 `stoichiometry_tolerance` 时任务失败。

如果所需超胞超过 `--max-supercell-atoms`（默认 2000），任务在规划阶段就会被拒绝，
避免跑完阶段 1 才失败。

### 6.4 自适应阶段预算

默认关闭 `--adaptive-budget`，批量模式使用固定的 `n_candidates` / `n_relax` /
`relax_steps`。开启后会在调用引擎前，根据 **超胞原子数** 和 **当前阶段位置** 调整每个阶段的参数：

- 超胞越小、阶段越靠前：筛选范围更宽，弛豫候选更多；
- 超胞越大、阶段越靠后：减少 `n_relax`，增加 `relax_steps`。

具体做法：

1. 原子数在 200–800 之间线性映射为 `size`（0–1）；小于 200 视为 0，大于 800 视为 1；
2. 阶段位置映射为 `stage = stage_index / (总阶段数 - 1)`（0–1）；
3. `n_candidates` 和 `n_relax` 分别用阶段因子和原子数因子相乘：

   ```text
   n_candidates = 基准值 × stage_factor(1.5 → 0.75) × size_factor(1.0 → 0.8)
   n_relax      = 基准值 × stage_factor(2.0 → 0.5)  × size_factor(1.0 → 0.45)
   ```

4. `relax_steps` 用阶段和原子数的综合复杂度插值，且不会低于基准值：

   ```text
   complexity   = 0.75 × stage + 0.25 × size
   relax_steps  = 基准值 × (1.0 → 1.5)
   ```

原子数越大，`size_factor` 越小，单阶段任务的 `n_relax` 不会像小胞那样放大；后段
任务则会进一步减少弛豫数，同时增加步数。

以默认值 `n_candidates=200, n_relax=10, relax_steps=1000` 为例：

| 场景 | n_candidates | n_relax | relax_steps |
| --- | --- | --- | --- |
| 单阶段、约 150 原子 | 300 | 20 | 1000 |
| 3 阶段、约 150 原子，阶段 1 | 300 | 20 | 1000 |
| 3 阶段、约 150 原子，阶段 2 | 220 | 12 | 1200 |
| 3 阶段、约 150 原子，阶段 3 | 150 | 5 | 1400 |
| 单阶段、约 1000 原子 | 240 | 9 | 1100 |
| 3 阶段、约 1000 原子，阶段 3 | 120 | 3 | 1500 |

自适应后的 `n_relax` 通常最低为 3（且不超过 `n_candidates`）。显式传入的 `--n-candidates`、`--n-relax`、
`--relax-steps` 会覆盖对应参数的自动调整；默认不开启自适应。实际采用的预算会写进 `run.log` 的
`budget:` 行。

### 6.5 调用引擎

除 base-only 阶段外，每个阶段都会启动一个 `generate_stru.py` 子进程，并传入：

```text
--n-candidates / --n-relax / --fmax / --relax-steps（由 6.4 的预算决定）
--relax-optimizer / --mlip / --device
--base-structure（如果已找到本地基体）
--model（显式指定，或使用各后端在 models/ 下的默认模型）
--substitution-sampler random
```

另外，批量模式会自动：

- 对 `S → O/Se/Cl/Br/I/F` 使用 `--host-site-filter free-anion-prefer`，
  优先占据自由阴离子位点，再占据骨架位点；
- 对极稀掺杂（`amount < 0.05`）把原子预算提高到至少 1500。

### 6.6 日志与进度

| 文件 | 内容 |
| --- | --- |
| `run.log` | 带时间戳的实时日志 |
| `run_raw/` | 每个任务每个阶段的完整子进程输出；目录跟随 `--log` 所在目录，不是固定放在 output 根目录 |
| `progress.csv` | 机器可读的任务状态和统计 |
| `plan.csv` | 规划结果：父体、阶段、超胞原子数、阶段详情、跳过原因 |
| `summary.log` | 运行结束后的逐目标汇总 |

`progress.csv` 的主要列：

```text
task_index, id, formula, base, parent, stages, supercell_atoms, status,
candidate_count, screened_count, selected_for_relaxation,
relaxed_count, converged_count, best_energy_per_atom_ev,
best_converged, output_dir, error, elapsed_s
```

其中 `id` 与 `formula` 相同，保留该列只为兼容旧文件；任务匹配以 `formula` 为准。

任务状态包括：

```text
pending / planned / running / done / base_done / failed / skipped
done_resumed / skipped_resumed
```

每次运行结束会自动调用 `summarize_results.py`，同时更新
`<output_root>/summary.log` 和 `<output_root>/print-out-summary.log`。

---

## 7. 单目标引擎 `generate_stru.py`

### 7.1 处理步骤

| 步骤 | 内容 |
| --- | --- |
| 1 | 确定基体结构：`--base-structure` → `basestru/` → Materials Project |
| 2 | 约化为 primitive；`--keep-cell` 时保留给定胞 |
| 3 | 规划超胞，使目标组成可以整数化 |
| 4 | 计算 host 移除数、dopant 添加数、Li 补偿数，并报告组成偏差 |
| 5 | 分析基体 primitive 的 Wyckoff 信息 |
| 6 | 需要插入原子时，做几何间隙位点搜索 |
| 7 | 生成候选构型，写入 `candidates/`，支持断点续跑 |
| 8 | 用 MLIP 后端做单点能筛选（默认 MatterSim） |
| 9 | 取筛选能量最低的前 N 个候选做批量弛豫 |
| 10 | 按弛豫能量排序，输出 `best_structure.cif`、`ranking.csv`、`summary.json` |

### 7.2 化学计量与超胞

引擎需要把目标化学式中的分数下标变成整数原子数。`--scaling` 有两种模式：

- `auto`：按所有下标分母的最小公倍数自动选择体积倍数；
- 显式矩阵：例如 `--scaling 1,2,5`，体积倍数 = 三个分量之积。

`--max-supercell-atoms` 是 `auto` 模式的原子数预算。精确整数化超过预算时：

- 默认允许改用有理逼近，并显式报告组成/取代比例偏差；
- `--no-allow-stoichiometry-approximation` 则直接报错；
- 偏差超过 `--stoichiometry-tolerance`（默认 3%）仍然报错。

### 7.3 取代位点控制

| 参数 | 作用 |
| --- | --- |
| `--host-wyckoff 1c` | 只允许取代基体 primitive 中指定 Wyckoff 轨道的 host 位点 |
| `--host-site-filter all` | 所有 host 位点都可取代（默认） |
| `--host-site-filter free-anion` | 只取代「自由阴离子」位点，数量不够时直接报错 |
| `--host-site-filter free-anion-prefer` | 先占满自由阴离子位点，不够时再取代骨架位点 |
| `--host-framework-element P,Si` | 判断自由阴离子时使用的骨架元素 |
| `--host-framework-cutoff 3.0` | host 到骨架元素的最小距离阈值（Å） |
| `--substitution-sampler greedy` | 贪心分散掺杂原子，适合极稀掺杂（默认） |
| `--substitution-sampler random` | 均匀随机取位点，适合需要遍历构型的场景 |

低对称（P1）有序胞中 Wyckoff 标签可能不可用，此时应使用距离判据
`free-anion` / `free-anion-prefer`。

### 7.4 候选生成

- 纯取代且组合数不超过 2000 时，直接枚举全部组合；
- 否则按结构判重抽样，穷尽后自动提前结束；
- 因此实际候选数可能少于 `--n-candidates`；
- 需要插入补偿原子时，先做随机几何采样，再按 clearance 和位点间距筛选；
- 每个候选都记录取代位点、插入位点、移除位点和 CIF 文件。

### 7.5 MLIP 筛选与弛豫

- 后端：`--mlip mattersim`（默认）/ `mace` / `chgnet` / `sevenn` / `grace` / `orb` / `none`（只生成结构，不筛选、不弛豫）；
- `mace` 自动使用 `.venv-mace`，其余后端（含 `orb`）使用 `.venv`；
- 筛选：批量单点能，按 `--screen-batch-size` 分块，默认 8；
- 弛豫：取筛选能量最低的 `--n-relax` 个候选，默认 `min(n_candidates, 20)`；
- 优化器：`FIRE`（默认）或 `BFGS`；
- 是否优化晶胞：`--relax-cell` / `--no-relax-cell`，默认优化；
- 收敛标准：`--fmax`，默认 0.05 eV/Å；
- 最大步数：`--relax-steps`；
- 设备：`--device auto/cpu/cuda/mps`。

如果所有候选都没有收敛，任务仍会完成，但会打印警告；`summary.json` 中
`converged_count` 为 0。

### 7.6 断点续跑

引擎用两个指纹判断缓存是否有效：

- **候选指纹**：base/target、host/dopant、scaling、seed、候选数量等；
- **ML 指纹**：候选指纹、MLIP 后端、模型身份、fmax、步数、优化器、弛豫批次等。

指纹一致的候选、单点能和弛豫结果会被复用；修改了会影响的参数后，旧结果自动失效，
不需要手工删除 `screening.csv` 或 `relaxed/`。

---

## 8. 输出文件

### 8.1 批量输出

```text
output/<project>/
├── plan.csv
├── progress.csv
├── run.log
├── run_raw/
│   └── <化学式>_stage01.log
├── summary.log
├── <化学式>/
│   ├── ...（最终阶段的完整引擎输出）
│   └── error.txt（仅任务失败时生成，含原因和 traceback）
└── _stages/
    └── <化学式>/
        └── 01_<intermediate formula>/
            └── ...（中间阶段输出）
```

任务失败时，对应任务目录会写 `error.txt`，包含 `task/formula/base`、失败原因、日志路径和 traceback。

### 8.2 单目标输出

| 文件 | 说明 |
| --- | --- |
| `base_input.cif` | 实际使用的起始结构 |
| `base_primitive.cif` | primitive 约化后的结构 |
| `base_supercell.cif` | 扩胞后的基体 |
| `wyckoff_report.json` | Wyckoff 分析结果 |
| `candidates/candidate_XXXX.cif` | 生成的候选结构 |
| `candidates/candidates_meta.json` | 候选的取代/插入/移除位点元数据 |
| `screening.csv` | 单点能筛选结果（带指纹） |
| `relaxed/candidate_XXXX.cif` | 单个候选的弛豫结构 |
| `relaxed/candidate_XXXX.json` | 单个候选的弛豫元数据（带指纹） |
| `relaxed/rank_XXX_candidate_XXXX.cif` | 按弛豫能量排序后的结构 |
| `best_structure.cif` | 最优结构 |
| `ranking.csv` | 筛选 + 弛豫汇总表 |
| `summary.json` | 计数、收敛情况和最优能量 |
| `results.json` | 完整运行记录：组成计算、候选、筛选、弛豫、配置 |

`ranking.csv` 的主要列：

```text
candidate_id, candidate_file,
initial_energy_ev, initial_energy_per_atom_ev, initial_rank,
selected_for_relaxation, converged, relaxation_steps, relaxation_seconds,
relaxed_energy_ev, relaxed_energy_per_atom_ev, relaxed_rank,
relaxed_file, error
```

---

## 9. 常用命令速查

### 批量

```bash
# 规划
uv run main/batch_generate.py --profile profiles/default.json --dry-run

# 全量
uv run main/batch_generate.py --profile profiles/default.json

# 指定任务 + 续跑
uv run main/batch_generate.py --profile profiles/default.json --only Li5.7PS4.7Cl1.3 --resume

# 指定 base 化学式（需与清单中的值一致）
uv run main/batch_generate.py --profile profiles/default.json --label Li6PS5Cl

# 限制前 5 个
uv run main/batch_generate.py --profile profiles/default.json --limit 5

# 开启自适应预算（默认关闭，所有阶段使用固定参数）
uv run main/batch_generate.py --profile profiles/default.json --adaptive-budget

# 禁止回退 Materials Project（默认允许回退）
uv run main/batch_generate.py --profile profiles/default.json --no-mp

# 检查基体
uv run main/batch_generate.py --profile profiles/default.json --check-bases
```

### 单目标

```bash
uv run main/generate_stru.py \
  --base-formula Li6PS5Cl \
  --target-formula Li5.7PS4.7Cl1.3 \
  --host S --dopant Cl \
  --base-structure main/basestru/Li6PS5Cl.cif \
  --scaling auto \
  --n-candidates 50 --n-relax 10 \
  --device cuda \
  --output output/manual/Li5.7PS4.7Cl1.3
```

只生成结构、不做 MLIP 计算：

```bash
uv run main/generate_stru.py ... --mlip none
```

---

## 10. 常见问题

### 提示 `需要 mp-api` 或 `未设置 MP_API_KEY`

Materials Project 是云端 API，不需要安装本地数据库；`mp-api` 只是客户端，
已在依赖中。本地 `basestru/` 没有对应基体时：

1. 把基体 CIF 放到 `main/basestru/`；
2. 设置 `MP_API_KEY`（https://materialsproject.org/api）：项目根目录的 `.env` 会自动加载，
   也可以直接 `export MP_API_KEY=...`；`.env` 已被 Git 忽略，服务器上需要单独创建或
   复制，不要提交到仓库；
3. 批量模式默认允许回退 MP（`no_mp=false`），加 `--no-mp` 可禁止；
4. 单目标引擎默认会自动回退 MP；想强制走 MP 可加 `--no-use-basestru`。

### 任务被标记为 SKIPPED

常见原因：

- `base` 不是可解析的母体化学式，或含不支持的元素；
- target 电荷不守恒；
- 找不到合法的 `host → dopant` 取代路径；
- 非掺杂元素与父体不一致；

化学式重复时默认只保留第一次出现的行，不会进入 SKIPPED 列表；加
`--keep-duplicates` 会直接报错。

具体原因见 `plan.csv` 的 `error` 列和 `run.log`。

### 超胞超过原子预算

报错会给出所需体积倍数和原子数。可以：

- 提高 `--max-supercell-atoms`；
- 降低 `--min-formula-units`；
- 换一个更小的父体；
- 接受有理逼近（默认已允许），并检查偏差是否在容差内。

### 弛豫没有收敛

可以：

- 增加 `--relax-steps`；
- 放宽 `--fmax`；
- 检查超胞是否过大；
- 使用 `--no-relax-cell` 先做固定晶胞测试；
- 在 GPU 上运行，CPU 只适合冒烟测试。

### 日志中只有 `[Screen]` 没有 `[Relax]`

说明筛选阶段还没结束，或者 `--mlip none` 关闭了 ML 流程。批量模式下可以查看
`run_raw/<task>_stage01.log` 的完整输出。

### 结果目录冲突

默认会按化学式去重。化学式现在是唯一追踪键，重复组成无法单独追踪；加
`--keep-duplicates` 会直接报错，请合并重复行。

---

## 11. 已知限制

- 当前清单按 Tab 分隔读取，不解析逗号分隔的 CSV。
- 每个阶段只支持一种 `host → dopant` 取代；复杂组成会被拆成多个阶段。
- 电荷平衡优先使用项目内置价态，再尝试 pymatgen 的常见价态；仍无法平衡时会跳过。
- 几何间隙搜索是随机采样，不保证找到所有空隙位点。
- MatterSim 能量用于相对排序，不等同于 DFT 形成能。
- 自适应预算默认关闭；开启后基于原子数和阶段位置的经验规则缩放，不是实际性能模型
  （`--adaptive-budget`）。
- profile 中的引擎参数是全局的，不能按目标或按阶段分别设置；需要这种粒度时
  要扩展 TSV 列或直接逐阶段调用 `generate_stru.py`。
- 批量任务是串行的，不会自动并行；GPU 利用率主要来自单个任务的批量化筛选/弛豫。


---

## 12. 参数分层

用户日常只需要改 `profiles/default.json`。代码内部的分层是：

| 层 | 位置 | 作用 |
| --- | --- | --- |
| 用户配置 | `profiles/default.json` | 批量输入/输出、父体库、所有运行默认值 |
| 批量调度 | `main/batch_generate.py` | 读取 profile、规划阶段、拼 `generate_stru.py` 命令 |
| 引擎参数模型 | `main/generation_params.py` | 定义 `generate_stru.py` 的参数类型、校验和 CLI |

`GenerationParams` 仍然可以用于 Python 调用：

```python
from main.generation_params import GenerationParams

params = GenerationParams(
    base_formula="Li6PS5Cl",
    target_formula="Li5.5PS4.5Cl1.5",
    host_element="S",
    dopant_element="Cl",
    n_candidates=200,
    n_relax=10,
)
```

新增一个**引擎参数**时：

1. 在 `GenerationParams` 增加字段；
2. 如果批量也要支持，把它加入 `BATCH_ENGINE_FIELDS`；
3. 在 `build_command()` 中转发给子进程；
4. 在 `profiles/default.json` 增加默认值；
5. 更新 README。

新增一个**批量专用参数**时，只需要改 `batch_generate.py` 的 parser、profile 白名单和 profile 模板。
