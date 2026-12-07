# 3d-model-validation

Skill for non-destructive quality screening of RGB-to-3D outputs.

## Contents

- `SKILL.md`: agent instructions and interpretation rules.
- `scripts/validate_model.py`: command-line validation tool.
- `requirements.txt`: Python dependencies.
- `config/default_thresholds.json`: editable screening thresholds.
- `references/metrics.md`: metric definitions and caveats.

## Quick start (Windows PowerShell)

```powershell
cd D:\nckh_2\skills\3d-model-validation
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python scripts\validate_model.py `
  --mesh "D:\nckh_2\outputs\final_mesh.obj" `
  --point-cloud "D:\nckh_2\outputs\point_cloud.ply" `
  --output "D:\nckh_2\validation_reports\final"
```

If PowerShell blocks activation, use CMD activation:
`.\.venv\Scripts\activate.bat` from CMD, or invoke `.venv\Scripts\python.exe` directly.

## Integration

Run validation after the mesh exporter/refinement step has completed. Do not call validation while the OBJ is still being written. The validator does not edit input geometry.

## Exit codes

- `0`: PASS
- `1`: WARNING
- `2`: FAIL / input or execution error

The default thresholds are generic screening values. Calibrate them against representative scans from your own capture setup before using them as research acceptance criteria.
