"""Unit tests for YAML config loading (including fallback parser) and G1 29-DOF specs."""

from __future__ import annotations

import unittest

from roboticx_sim_harness.config import get_repo_root, load_harness_config, load_yaml_file
from roboticx_sim_harness.core.g1_specs import (
    ALL_G1_29DOF_JOINTS,
    ARM_SDK_WEIGHT_INDEX,
    G1JointMapper,
    LEG_JOINT_NAMES,
    LowerBodyIsolationError,
    UPPER_BODY_JOINT_NAMES,
    list_all_leg_indices,
)


class TestConfigAndSpecs(unittest.TestCase):
    def test_all_config_combinations_load(self) -> None:
        for backend in ("sim_genesis", "sim_isaaclab", "sim_mujoco", "real_g1"):
            for s2 in ("deepseek", "openai", "local_vllm"):
                for transport in ("stdio", "streamable-http"):
                    cfg = load_harness_config(
                        backend=backend, s2_model=s2, mcp_transport=transport
                    )
                    self.assertEqual(cfg.backend.backend, backend)
                    self.assertEqual(cfg.s2_model.provider, s2)
                    self.assertEqual(cfg.mcp.transport, transport)
                    self.assertEqual(cfg.s1_training.policy_family, "act")
                    self.assertTrue(cfg.backend.s0_wbc.lower_body_locked)

    def test_embodiment_yaml_matches_specs(self) -> None:
        path = get_repo_root() / "configs" / "embodiment" / "g1_29dof.yaml"
        data = load_yaml_file(path)
        self.assertEqual(data["dof_total"], 29)
        self.assertEqual(data["lower_body_dof"], 12)
        self.assertEqual(data["upper_body_dof"], 17)
        self.assertEqual(data["arm_sdk_weight_index"], ARM_SDK_WEIGHT_INDEX)
        self.assertEqual(tuple(data["joints"]["lower_body_s0_isolated"]), LEG_JOINT_NAMES)

    def test_joint_mapper_bijective_and_isolates_legs(self) -> None:
        mapper = G1JointMapper()
        self.assertEqual(len(ALL_G1_29DOF_JOINTS), 29)
        self.assertEqual(len(LEG_JOINT_NAMES), 12)
        self.assertEqual(len(UPPER_BODY_JOINT_NAMES), 17)
        self.assertEqual(list_all_leg_indices(), list(range(12)))

        for idx, name in enumerate(ALL_G1_29DOF_JOINTS):
            self.assertEqual(mapper.get_index(name), idx)
            self.assertEqual(mapper.get_name(idx), name)

        with self.assertRaises(LowerBodyIsolationError):
            mapper.validate_upper_body_dict({"left_hip_pitch_joint": 0.1})

        with self.assertRaises(KeyError):
            mapper.validate_upper_body_dict({"nonexistent_joint": 0.1})

    def test_pack_and_unpack_arm_sdk(self) -> None:
        mapper = G1JointMapper()
        cmd = {"left_elbow_joint": -0.4, "right_wrist_yaw_joint": 0.25}
        buf = mapper.pack_arm_sdk_array(cmd, weight=0.75)
        self.assertAlmostEqual(buf[ARM_SDK_WEIGHT_INDEX], 0.75)
        self.assertAlmostEqual(buf[mapper.get_index("left_elbow_joint")], -0.4)
        self.assertAlmostEqual(buf[mapper.get_index("right_wrist_yaw_joint")], 0.25)

        unpacked = mapper.unpack_lowstate_array(buf[:29], include_legs=False)
        self.assertEqual(len(unpacked), 17)
        self.assertAlmostEqual(unpacked["left_elbow_joint"], -0.4)


if __name__ == "__main__":
    unittest.main()
