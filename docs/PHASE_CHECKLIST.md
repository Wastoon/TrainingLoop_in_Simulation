# Phase 0–5 Acceptance Checklist

## Phase 0: Base Scaffolding & Dual-Sim Alignment
- [x] Modular 4-layer repository layout, `.gitignore`, `.env.example`, `pyproject.toml`, `Makefile`.
- [x] Unified YAML configs (`embodiment`, `backends`, `s2_models`, `mcp`, `training`) with pure-Python fallback loader.
- [x] Canonical G1 29-DOF specs, name-based mapper, S0 12-leg WBC isolation guard.
- [x] Core Pydantic v2 schemas (`Pose6D`, `ExecutionStatus`, `ErrorCode`, `PrimitiveTrace`, `TraceHistoryWindow`).
- [x] Single-source-of-truth 3-camera extrinsics (`head_rgbd`, `left_wrist_rgbd`, `right_wrist_rgbd`), minimal MJCF, idempotent MJCF/USD patchers, and projection alignment check (`< 1.5 cm`).
- [x] `UnitreeDDSBridge` (mock / sim_dds / real_g1), `MuJoCoDryRunSandbox` (MuJoCo + analytic fallback), `IsaacLabSimBridge` contract, `G1HarnessAPI` baseline.
- [x] Local unit tests & `verify_phase0_alignment.py` passing (`tracking_error_rad < 0.03`, `reprojection_error_cm < 1.5`).
- [ ] Remote GPU DevBox: install Isaac Lab + Unitree SDK2, patch full Unitree G1 USD/MJCF meshes, verify S0 WBC standing & live `sim_dds` tracking error `< 0.03 rad`.

## Phase 1: Embodied Core
- [x] Fast `< 2 ms` analytic 7-DOF IK solver (`FastAnalytic7DOFIKSolver`) + remote `PinocchioPinkIKSolver` adapter (`planning/pink_ik.py`).
- [x] 3D voxel/capsule obstacle avoidance planner (`VoxelCollisionAvoidancePlanner`, `>= 95%` target) + remote `CuRoboMotionPlanner` adapter (`planning/voxel_planner.py`).
- [x] All 16 atomic primitives implemented on `G1HarnessAPI` including `move_along_axis` force guard, `follow_arc_motion`, `move_bimanual_sync`, `set_hand`, `release_and_retract`, `navigate_to_object`, `walk_relative`, `adjust_torso`, `run_s1_skill`.
- [x] 10 out-of-bounds / self-collision / scene-collision / torque / CoM / S0-leg gating cases intercepted at `100%`.
- [ ] Remote GPU DevBox: bind live `Pinocchio + Pink` and `cuRobo` once G1 URDF & CUDA stack are mounted.

## Phase 2: Open Perception & Active Vision
- [x] Fix dual-wrist camera optical axes (`+Z_cv == [0, 0, -1]`) & orientation-aware `move_arm_to_inspect`.
- [x] Pinhole Z-buffer RGB-D renderer, 3D back-projection, occlusion/uncertainty diagnostics & multi-view fusion (`perception/`).
- [x] Pluggable remote GPU adapters (`GroundingDINODetector`, `Florence2Detector`, `SAM2Segmentor`, `AnyGraspPredictor`, `VLMKeypointAffordancePredictor`).
- [x] 10 unseen daily objects 3D localization (`< 2.0 cm`) & `> 50%` occlusion active wrist-camera refinement (error reduction `>= 50%`).
- [ ] Remote GPU DevBox: bind live GroundingDINO / Florence-2 + SAM 2 + AnyGrasp weights on RTX renders.

## Phase 3: MCP Gateway & Dual Runtime
- [x] `G1MCPGateway` + FastMCP adapter + stdlib JSON-RPC 2.0 supporting both `stdio` and `streamable-http` (`16` tools + `2` resources: `g1://embodiment/specs`, `g1://skills/active`).
- [x] Symbolic `SkillLibrary` (`core/skill_library.py`) & DeepSeek Harness mount config (`configs/mcp/deepseek_harness_mcp.json`).
- [x] Multi-backend S2 client (`deepseek`, `openai`, `local_vllm`, `scripted`) + `HeadlessOrchestrator` with `<= 3` step HD image sliding window & JSONL replay.
- [x] 20-step continuous long-horizon episode passes with zero context overflow & real subprocess `StdioMCPClient` round-trip.
- [ ] Remote GPU DevBox: start `streamable-http` server with `fastmcp` and attach live DeepSeek Harness UI & API key.

## Phase 4: Managed Training Loop (Lightweight S1)
- [x] Open-world curriculum generator (disjoint train/heldout) & `AutomaticTaskJudge` (`training/curriculum.py`).
- [x] 20–50Hz DDS sidecar recorder, cleanliness gate & LeRobot/HDF5(+NPZ fallback) exporter (`training/recorder.py`).
- [x] S2 symbolic skill distiller (`training/s2_distiller.py`) reducing steps & tokens `>= 30%` on A/B held-out eval.
- [x] Lightweight S1 ACT-style trainer, held-out gate & atomic hot-reload into `run_s1_skill()` (`training/s1_trainer.py`, `training/flywheel.py`).
- [x] Unattended 50-episode flywheel run with 0 crashes & clean-only export.
- [ ] Remote GPU DevBox: bind PyTorch `LeRobotACTTrainerAdapter` with real `h5py` HDF5 & RTX video streams.

## Phase 5: Flywheel Integration & Real G1 Readiness
- [x] End-to-end held-out integration across 3 task families (`occlusion_grasp`, `articulated_drawer_door`, `bimanual_coop`): `>= +20%` success rate gain & shorter mean duration after 1 flywheel round.
- [x] Config-only `backend: real_g1` switch factory (`backends/factory.py`) & `run_real_g1_preflight()` parity validator (including `sim_genesis`, `sim_isaaclab`, `sim_mujoco`, `real_g1`).
- [x] Genesis (`sim_genesis`) GPU PBR Rasterizer backend (`backends/genesis_sim_env.py`, `configs/backends/sim_genesis.yaml`) aligned to `wrist_cameras_extrinsics.json` SSOT with `MuJoCoDryRunSandbox` retained for online safety gating.
- [x] Deliverable bundle verified & reloadable (`dataset/`, `skills/skill_library.json`, `checkpoints/s1/`, `configs/real_g1.yaml`, `real_g1_preflight.json`, `flywheel_eval_report.json`).
- [ ] Physical G1 host: install `unitree_sdk2py` + `cyclonedds`, attach onboard S0 WBC, confirm `network_interface` & live DDS e-stop test.
