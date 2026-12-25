# Architecture Overview

## Four-Layer Decoupled Architecture

1. **Layer 4 — Agent Runtime (`runtime/`)**:
   - Interactive debugging via DeepSeek Harness (UI, trace replay, human takeover).
   - Batch training via Headless Orchestrator Client.
   - Multi-backend S2 reasoning abstraction via OpenAI-compatible endpoints (`deepseek`, `openai`, `local_vllm`).

2. **Layer 3 — MCP Protocol Gateway (`mcp_server/`)**:
   - FastMCP server supporting both `stdio` (local) and `streamable-http` (remote GPU DevBox).
   - Exposes 16 atomic MCP tools and 2 MCP resources (`g1://embodiment/specs`, `g1://skills/active`).
   - Enforces sliding-window image pruning via `TraceHistoryWindow` (only the most recent 3 steps retain HD images).

3. **Layer 2 — Embodied Core (`core/`, `planning/`, `perception/`, `training/`)**:
   - Canonical G1 29-DOF joint mapping (`g1_specs.py`) — strictly name-based, zero hard-coded positional indexing in public APIs.
   - Lower-body S0 WBC isolation: indices `0–11` (12 leg joints) are forbidden from Harness/S2 upper-body commands.
   - Mandatory dry-run gate (`MuJoCoDryRunSandbox`) before executing any upper-body trajectory (`max_arm_reach_m = 0.45`, `max_single_arm_payload_kg = 2.0`, `max_torque_ratio = 0.90`, `max_com_horizontal_offset_m = 0.12`).
   - Lightweight S1 training flywheel (Phase 4): 20–50 Hz DDS sidecar recording -> HDF5 / LeRobot dataset -> ACT / Diffusion Policy training -> hot-reload into `run_s1_skill()`.

4. **Layer 1 — Simulation & Execution (`backends/`)**:
   - `GenesisInteractiveSimEnv` (`sim_genesis`): primary GPU PBR Rasterizer + EGL offscreen RGB-D/segmentation simulation backend supporting Volta/Ampere/Hopper GPUs (no RT Cores required) and parallel `n_envs`.
   - `UnitreeDDSBridge` wraps `rt/lowstate`, `rt/arm_sdk` (weight slot index `29`), `rt/sportmodestate`, and Inspire 5-finger dexterous hand topics (`rt/inspire/cmd`, `rt/inspire/state`) across `mock`, `sim_dds`, and `real_g1` modes.
   - `MuJoCoDryRunSandbox` uses real `mujoco` when installed, or a deterministic analytic kinematic/static fallback for local macOS unit tests, providing millisecond pre-execution safety gating across all backends.
   - `MuJoCoInteractiveSimEnv` provides MuJoCo EGL interactive tabletop simulation as an alternate backend.
   - `IsaacLabSimBridge` defines the contract for RTX-capable Isaac Lab hosts + S0 WBC standing policy + RTX camera rendering.
   - `camera_alignment.py` + `assets/g1_29dof/cameras/wrist_cameras_extrinsics.json` serve as the single source of truth (SSOT) for head + dual-wrist RGB-D cameras across Genesis, MuJoCo (MJCF), and Isaac Lab (USD).

## Camera Frame Convention

- MuJoCo & USD camera local frames follow **OpenGL convention**: `-Z` forward, `+X` right, `+Y` up.
- Perception/projection modules follow **OpenCV optical convention**: `+Z` forward, `+X` right, `+Y` down.
- Conversion matrix: `R_gl_to_cv = diag(1, -1, -1)`.
