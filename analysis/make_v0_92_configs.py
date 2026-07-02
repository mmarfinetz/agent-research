"""Generate v0.92 experiment configs from the promoted v0.45 branch.

Two artifacts feed the research-improvement analyses:

  * Dose-response (#2): a *clean single-knob* sweep. We start from the promoted
    shared-regeneration config, zero the patch-debt / capacity channels so the only
    active coupling term is the consumption-pressure multiplier, and vary
    ``shared_regen_gamma`` across {0, 1, 2, 4, 6, 8}. At gamma=0 the regrowth delay
    reduces exactly to the flat independent delay, so the curve's zero point is a true
    no-coupling reference.

  * Residualization (#1): a matched ``independent`` baseline. The shared arm reuses the
    gamma=4 dose-response config, so both arms share identical physics apart from the
    coupling knob.

Run once from the repo root:  python3 analysis/make_v0_92_configs.py
"""
from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"
BASE_CONFIG = CONFIG_DIR / "v0_45_shared_regen_patchscope_pairedga_candidate003_contextjoint.yaml"

GAMMAS = [0.0, 1.0, 2.0, 4.0, 6.0, 8.0]

# Channels zeroed so shared_regen_gamma is the sole coupling knob.
CLEAN_KNOB_OVERRIDES = {
    "shared_regen_patch_debt_increment": 0.0,
    "shared_regen_patch_debt_decay": 0.0,
    "shared_regen_patch_debt_delay_scale": 0.0,
    "shared_regen_patch_capacity_scale": 0.0,
    "shared_regen_patch_min_capacity_fraction": 0.0,
}


def _gamma_tag(gamma: float) -> str:
    return str(int(gamma)) if float(gamma).is_integer() else str(gamma).replace(".", "p")


def main() -> None:
    base = json.loads(BASE_CONFIG.read_text())
    written = []

    for gamma in GAMMAS:
        cfg = json.loads(json.dumps(base))  # deep copy
        cfg["env"]["condition"] = "shared_regen"
        cfg["env"].update(CLEAN_KNOB_OVERRIDES)
        cfg["env"]["shared_regen_gamma"] = float(gamma)
        tag = _gamma_tag(gamma)
        cfg["output_dir"] = f"runs/v0_92/dose_response_gamma{tag}"
        path = CONFIG_DIR / f"v0_92_doseresponse_gamma{tag}.yaml"
        path.write_text(json.dumps(cfg, indent=2) + "\n")
        written.append(path)

    # Matched independent baseline (shared arm for #1 reuses the gamma=4 dose config).
    indep = json.loads(json.dumps(base))
    indep["env"]["condition"] = "independent"
    indep["env"].update(CLEAN_KNOB_OVERRIDES)
    indep["env"]["shared_regen_gamma"] = 0.0
    indep["output_dir"] = "runs/v0_92/residualization_independent"
    indep_path = CONFIG_DIR / "v0_92_residualization_independent.yaml"
    indep_path.write_text(json.dumps(indep, indent=2) + "\n")
    written.append(indep_path)

    for path in written:
        print(f"wrote {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
