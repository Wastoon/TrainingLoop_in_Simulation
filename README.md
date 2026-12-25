# TrainingLoop_in_Simulation (`roboticx_sim_harness`)

Unitree G1 (29-DOF + **Inspire 五指灵巧手**) 开放环境交互训练 **Agentic Harness** 系统（Training Flywheel），采用四层解耦架构：

- **Layer 4 (`runtime/`)**: 调试期接入 DeepSeek Harness；批量训练期使用 `HeadlessOrchestrator`，支持多后端 S2 推理/视觉模型（`local_vllm` / `deepseek` / `openai` / `openai_internal`）。
- **Layer 3 (`mcp_server/`)**: FastMCP 协议网关，同时支持本地 `stdio` 与远程 GPU 服务器 `streamable-http`，暴露 **16 个标准化 MCP Tools** 与 **2 个 Resources**（`g1://embodiment/specs`、`g1://skills/active`），内置历史图像滑动窗口防上下文溢出。
- **Layer 2 (`core/`, `planning/`, `perception/`, `training/`)**: 具身核心、G1 29-DOF 本体规范、安全门控、主动视觉补视角、快速解析 IK（`< 2 ms`）、体素避障、S2 符号蒸馏（`SkillLibrary`）、S1 策略训练（Lightweight ACT / PyTorch CUDA MLP / Vision-Conditioned S1）与 **Rerun.io (`.rrd`) 交互式导出器**。
- **Layer 1 (`backends/`)**: 5 后端统一配置对齐（`sim_genesis`、`sim_mujoco`、`sim_mujoco_inspire_v7`、`sim_isaaclab`、`real_g1`），通过关节名映射与 `rt/arm_sdk`（权重槽位 29）统一接口，下肢 12 自由度严格隔离并交由常驻 S0 WBC 托管。

## v1 已验证里程碑（`ai043_kitchen_v2` 全链路闭环）

| 指标 | 实测结果 |
|---|---|
| 本地 / 远端 V100 单元测试 | **78 / 78 PASS**，Phase 0–5 全部 `overall_passed: true` |
| 5 后端 `real_g1` 配置预检 | **5 / 5 PASS**（DDS/50Hz、S0 隔离、三相机外参 SSOT、SDK2 路由） |
| 真实多模态 S2（`Qwen/Qwen2-VL-7B-Instruct`） | 本地 vLLM `fp16` 识别真实厨房 RGB 并发起 `locate_object_3d` → `run_s1_skill` |
| 纯物理零瞬移抓起（`Omni-NSM v7` + `DexGraspAnything-Inspire`） | 纸袋 `+12.52 cm`（4 接触 / 30.82 N），3 本书 `+14.89 / +14.80 / +13.76 cm`（7 接触，桌面接触 `0`，`fell: false`） |
| 脏轨迹自动拦截 | 过深摩卡壶（`0.86 m > 0.52 m`）与边缘滑脱回合（`-0.44 cm`）均被拒收 |
| 数据集与可视化 | 导出 **4 条干净回合 / 391 帧 25 Hz LeRobot HDF5** + 41-DoF NPZ + **5 个 Rerun `.rrd` 文件** |
| S1 V100 CUDA PyTorch 训练与热更新 | `initial_loss 0.369411 → final_loss 0.000391`（**-99.89%**），留出成功率 `1.0`，原子热更新回 `run_s1_skill()` |
| 全身 41-DoF 小脑（`Omni-NSM v6.1`） | Live ONNX 推理延迟 **`0.320 ms`**（`p95: 0.382 ms`），数值全有限 |

## 目录结构

```text
roboticx_sim_harness/
├── configs/                 # 统一 YAML 配置（本体、5 后端、S2 模型、MCP、场景、S1 训练）
├── assets/                  # 双端 G1 29-DOF 资产与三相机外参 SSOT
├── docs/                    # 架构说明、验收清单与高保真展示媒体（docs/media/）
├── scripts/
│   ├── run_nl_task.py               # 单条自然语言任务入口（支持 Genesis / MuJoCo / --cerebellum v7）
│   ├── run_full_kitchen_flywheel.py # 厨房全链路飞轮（VLM + 纯物理 + 洗数 + 蒸馏 + CUDA S1 + 热更新）
│   ├── export_flywheel_to_rerun.py  # Rerun.io (.rrd) 交互式轨迹/骨骼/遥测导出器
│   ├── phase0/ ... phase5/          # 分阶段量化验收脚本
│   └── remote/                      # 远程 GPU DevBox 同步与 vLLM 启动脚本
├── src/roboticx_sim_harness/
│   ├── config.py            # YAML 配置加载器（含无 PyYAML 纯 Python 回退）
│   ├── core/                # G1 规范、Pydantic schemas、Harness 16 原语、S1 Registry、SkillLibrary
│   ├── backends/            # DDS Bridge、Inspire 手、Genesis、MuJoCo、Omni-NSM v7/v6.1、scene loader、factory
│   ├── planning/            # 快速 IK、笛卡尔/弧线/双臂轨迹、体素避障
│   ├── perception/          # 3D 反投影、开放词表检测/可供性、主动视觉管线
│   ├── mcp_server/          # FastMCP 双传输网关（stdio + streamable-http）
│   ├── runtime/             # 多后端 S2 客户端与 Headless Orchestrator
│   └── training/            # 课程、25–50Hz 洗数录数器、S2 蒸馏器、S1 训练器、Rerun 导出器
├── tests/                   # 单元测试（本地 Python 3.9+ 无仿真依赖即可运行）
├── data/                    # 本地运行数据目录（已 gitignore）
└── runs/                    # 本地实验/日志输出目录（已 gitignore）
```

## 快速开始

```bash
cp .env.example .env  # 按需填写远程 DevBox 与 S2 API 配置（严禁提交 .env）
make verify-all       # 一键运行全部语法检查、78 项单元测试及 Phase 0–5 验收
```

### 运行厨房闭环飞轮与 Rerun 导出（远程 GPU DevBox）

```bash
# 通过环境变量注入外部模型/MJCF 路径（仓库内不硬编码任何私有路径）
export G1_INSPIRE_MJCF_PATH=/path/to/g1_29dof_inspire.xml
export OMNI_NSM_V7_ONNX=/path/to/g1_15dof_humoto_nsm_v7_moe.onnx
export DEXGRASP_INSPIRE_ONNX=/path/to/dexgrasp_anything_inspire_diff.onnx
export DEXGRASP_INSPIRE_META=/path/to/dexgrasp_anything_inspire_diff_meta.json
export OMNI_NSM_V6_41DOF_ONNX=/path/to/g1_41dof_omni_nsm_v6_1_moe.onnx
export OMNI_EMBODIED_ROOT=/path/to/OmniEmbodiedAISimulation

python3 scripts/run_full_kitchen_flywheel.py \
  --scene ai043_kitchen --s2-backend local_vllm --vlm-episodes 1 \
  --cerebellum v7 --trainer auto --export-rerun \
  --output-dir runs/live_full_kitchen_flywheel

# 在安装 rerun-sdk 的环境下导出或回放 .rrd
python3 scripts/export_flywheel_to_rerun.py \
  --run-dir runs/live_full_kitchen_flywheel \
  --compiled-scene-dir /path/to/compiled_scene
rerun runs/live_full_kitchen_flywheel/rerun/ai043_kitchen_flywheel_all_episodes.rrd
```

启动 MCP Server（双传输）：

```bash
make mcp-stdio   # 本地 stdio（DeepSeek Harness 调试）
make mcp-http    # 远程 GPU streamable-http（默认 0.0.0.0:8765/mcp）
```
