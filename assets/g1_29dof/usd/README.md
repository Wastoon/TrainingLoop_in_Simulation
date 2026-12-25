# G1 29-DOF USD Assets (Remote GPU DevBox)

Place the official Unitree G1 29-DOF USD file here on the remote GPU DevBox (e.g., exported from `unitree_sim_isaaclab` / `unitree_ros`), then run:

```bash
python3 scripts/phase0/patch_g1_usd_cameras.py \
  --usd-in assets/g1_29dof/usd/g1_29dof.usd \
  --extrinsics assets/g1_29dof/cameras/wrist_cameras_extrinsics.json \
  --usd-out assets/g1_29dof/usd/g1_29dof.patched.usd
```

On machines without Isaac Sim (`pxr`), pass `--dry-run` to emit the exact USD camera transform manifest JSON for automated alignment verification.
