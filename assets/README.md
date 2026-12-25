# Assets Directory

- `g1_29dof/cameras/wrist_cameras_extrinsics.json`: Single source of truth (SSOT) for `head_rgbd`, `left_wrist_rgbd`, and `right_wrist_rgbd` extrinsics & intrinsics.
- `g1_29dof/mjcf/g1_29dof_minimal.xml`: Lightweight minimal MJCF containing the complete 29-DOF kinematic tree (`pelvis`, `torso_link`, 12 leg joints, 3 waist joints, 7 left-arm joints, 7 right-arm joints) for Phase 0 alignment checks and headless MuJoCo smoke tests before pulling full Unitree mesh assets.
- `g1_29dof/usd/`: Target location on the remote GPU DevBox for the patched Isaac Lab G1 29-DOF USD asset.
