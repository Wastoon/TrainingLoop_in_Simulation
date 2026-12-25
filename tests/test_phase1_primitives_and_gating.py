"""Unit tests for all 16 atomic Harness primitives, force guard, and S1 hot-reload."""

from __future__ import annotations

import math
import unittest

from roboticx_sim_harness.backends.dds_bridge import UnitreeDDSBridge
from roboticx_sim_harness.core.g1_specs import G1JointMapper, compute_arm_fk_pelvis
from roboticx_sim_harness.core.harness import ATOMIC_PRIMITIVE_NAMES, G1HarnessAPI
from roboticx_sim_harness.core.perception_stub import (
    SceneObjectRecord,
    SimScenePerceptionProvider,
)
from roboticx_sim_harness.core.s1_registry import MockReachS1Skill, S1SkillRegistry
from roboticx_sim_harness.core.schemas import ErrorCode, ExecutionStatus, Pose6D
from roboticx_sim_harness.planning import BoxObstacle, PlanningScene


class TestPhase1PrimitivesAndGating(unittest.TestCase):
    def setUp(self) -> None:
        self.mapper = G1JointMapper()
        self.bridge = UnitreeDDSBridge(mode="mock", mapper=self.mapper)
        self.provider = SimScenePerceptionProvider(
            objects=[
                SceneObjectRecord(
                    object_id="bottle_01",
                    label="water bottle",
                    pose_pelvis=Pose6D(x=0.65, y=0.15, z=0.22),
                    occlusion_ratio=0.10,
                    pose_uncertainty_m=0.008,
                ),
                SceneObjectRecord(
                    object_id="cup_occluded",
                    label="occluded cup",
                    pose_pelvis=Pose6D(x=0.35, y=-0.15, z=0.20),
                    occlusion_ratio=0.72,
                    pose_uncertainty_m=0.045,
                ),
            ]
        )
        self.registry = S1SkillRegistry()
        self.registry.register(MockReachS1Skill(name="reach_v1", version="1.0.0"))
        self.harness = G1HarnessAPI(
            dds_bridge=self.bridge,
            perception_provider=self.provider,
            s1_registry=self.registry,
            mapper=self.mapper,
        )

    def test_all_16_primitive_names_exist(self) -> None:
        self.assertEqual(len(ATOMIC_PRIMITIVE_NAMES), 16)
        for name in ATOMIC_PRIMITIVE_NAMES:
            self.assertTrue(hasattr(self.harness, name), msg=f"Missing primitive {name}")

    def test_perception_and_occlusion_diagnostics(self) -> None:
        scan = self.harness.scan_environment()
        self.assertEqual(scan.status, ExecutionStatus.SUCCESS)
        self.assertEqual(scan.metrics["object_count"], 2.0)

        occ = self.harness.locate_object_3d("cup_occluded")
        self.assertEqual(occ.error_code, ErrorCode.VISUAL_OCCLUSION_AND_TILT_RISK)
        self.assertIsNotNone(occ.perception)
        assert occ.perception is not None
        self.assertGreater(occ.perception.occlusion_ratio, 0.50)

        aff = self.harness.detect_affordance("bottle_01", task_hint="grasp")
        self.assertEqual(aff.status, ExecutionStatus.SUCCESS)
        self.assertGreaterEqual(aff.metrics["candidate_count"], 1.0)

    def test_locomotion_and_torso_stay_s0_isolated(self) -> None:
        nav = self.harness.navigate_to_object("bottle_01", stand_distance_m=0.35)
        self.assertEqual(nav.status, ExecutionStatus.SUCCESS)
        walk = self.harness.walk_relative(dx_m=0.10, dy_m=-0.05, dyaw_rad=0.1)
        self.assertEqual(walk.status, ExecutionStatus.SUCCESS)

        # Verify S0 leg joints remain untouched at zero
        low = self.bridge.get_lowstate()
        self.assertTrue(all(v == 0.0 for v in low["leg_q"].values()))

        torso = self.harness.adjust_torso(
            waist_yaw_rad=0.15, waist_pitch_rad=0.05, torso_height_delta_m=-0.08
        )
        self.assertEqual(torso.status, ExecutionStatus.SUCCESS)
        self.assertAlmostEqual(
            self.harness.get_robot_state().torso_height_delta_m, -0.08, places=4
        )

    def test_move_along_axis_force_guard_and_release_retract(self) -> None:
        q_init = self.mapper.default_upper_body_pose()
        q_init.update({"right_shoulder_pitch_joint": -0.30, "right_elbow_joint": 1.30})
        self.bridge.send_upper_body_target(q_init, duration_s=0.8, target_weight=1.0)
        start_eef = self.harness.get_robot_state().right_eef_pose_pelvis
        assert start_eef is not None
        self.bridge.set_mock_contact_wall(
            "right",
            [start_eef.x + 0.04, start_eef.y, start_eef.z],
            [-1.0, 0.0, 0.0],
            stiffness_n_per_m=2000.0,
        )
        trace = self.harness.move_along_axis(
            arm="right", axis="+x", distance_m=0.09, step_size_m=0.008, stop_on_force_n=12.0
        )
        self.assertEqual(trace.error_code, ErrorCode.FORCE_GUARD_TRIGGERED)
        self.assertGreaterEqual(trace.metrics["contact_force_n"], 12.0)
        self.assertLess(trace.metrics["traveled_distance_m"], 0.065)

        self.bridge.clear_mock_contact_wall("right")
        hand = self.harness.set_hand("right", preset="power_grasp", torque_limit_nm=4.0)
        self.assertEqual(hand.status, ExecutionStatus.SUCCESS)
        rr = self.harness.release_and_retract("right", retract_distance_m=0.05, retract_axis="-x")
        self.assertEqual(rr.status, ExecutionStatus.SUCCESS)
        self.assertEqual(self.harness.get_robot_state().hand_states["right"].preset, "open")

    def test_follow_arc_and_bimanual_sync(self) -> None:
        q_init = self.mapper.default_upper_body_pose()
        q_init.update(
            {
                "right_shoulder_pitch_joint": -0.55,
                "right_elbow_joint": 0.70,
                "left_shoulder_pitch_joint": -0.55,
                "left_elbow_joint": 0.70,
            }
        )
        self.bridge.send_upper_body_target(q_init, duration_s=0.8, target_weight=1.0)
        r_pose = self.harness.get_robot_state().right_eef_pose_pelvis
        assert r_pose is not None
        pivot = [r_pose.x, r_pose.y - 0.16, r_pose.z]
        arc = self.harness.follow_arc_motion(
            arm="right",
            pivot_point_pelvis=pivot,
            axis_direction="+z",
            angle_rad=math.radians(20.0),
            compliance_stiffness=0.5,
            num_steps=8,
        )
        self.assertEqual(arc.status, ExecutionStatus.SUCCESS, msg=arc.message)

        q_l = dict(q_init)
        q_l["left_shoulder_pitch_joint"] = -0.65
        q_r = dict(q_init)
        q_r["right_shoulder_pitch_joint"] = -0.65
        l_target = Pose6D.from_matrix(compute_arm_fk_pelvis("left", q_l)["eef"])
        r_target = Pose6D.from_matrix(compute_arm_fk_pelvis("right", q_r)["eef"])
        bi = self.harness.move_bimanual_sync(l_target, r_target, duration_s=1.0)
        self.assertEqual(bi.status, ExecutionStatus.SUCCESS, msg=bi.message)

    def test_s1_skill_hot_reload(self) -> None:
        res1 = self.harness.run_s1_skill("reach_v1")
        self.assertEqual(res1.status, ExecutionStatus.SUCCESS)
        self.assertEqual(res1.arguments["skill_version"], "1.0.0")

        self.registry.hot_reload(
            "reach_v1", MockReachS1Skill(name="reach_v1", version="2.0.0")
        )
        res2 = self.harness.run_s1_skill("reach_v1")
        self.assertEqual(res2.status, ExecutionStatus.SUCCESS)
        self.assertEqual(res2.arguments["skill_version"], "2.0.0")

    def test_scene_collision_gate_on_move_eef(self) -> None:
        q_goal = self.mapper.default_upper_body_pose()
        q_goal.update({"right_shoulder_pitch_joint": -0.6, "right_elbow_joint": 0.6})
        p_goal = compute_arm_fk_pelvis("right", q_goal)["eef"][:3, 3]
        self.harness.planning_scene = PlanningScene(
            boxes=[
                BoxObstacle(
                    "blocker",
                    (float(p_goal[0]), float(p_goal[1]), float(p_goal[2])),
                    (0.06, 0.06, 0.06),
                )
            ]
        )
        res = self.harness.move_eef("right", Pose6D.from_matrix(compute_arm_fk_pelvis("right", q_goal)["eef"]))
        self.assertEqual(res.status, ExecutionStatus.BLOCKED)
        self.assertEqual(res.error_code, ErrorCode.SCENE_COLLISION)


if __name__ == "__main__":
    unittest.main()
