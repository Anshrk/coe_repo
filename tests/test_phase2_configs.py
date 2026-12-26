"""Phase 2 configs differ from their headline origin in exactly the declared fields."""
from pathlib import Path

import pytest
import yaml

from src.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
P2 = CONFIGS / "phase2"


def _headline(model, seed):
    return CONFIGS / (f"{model}.yaml" if seed == 0 else f"{model}_seed{seed}.yaml")


def _flat(doc, prefix=""):
    out = {}
    for k, v in doc.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        else:
            out[key] = v
    return out


def _diff(a, b):
    fa, fb = _flat(a), _flat(b)
    return {k for k in fa.keys() | fb.keys() if fa.get(k) != fb.get(k)}


GN = [(m, s) for m in ("baseline", "bottleneck", "control") for s in (0, 1, 2)]
EXTRA = [(m, s) for m in ("baseline", "bottleneck") for s in (3, 4, 5, 6, 7)]


@pytest.mark.parametrize("model,seed", GN)
def test_groupnorm_differs_in_run_id_and_norm_only(model, seed):
    path = P2 / f"{model}_gn_seed{seed}.yaml"
    here = yaml.safe_load(path.read_text())
    there = yaml.safe_load(_headline(model, seed).read_text())
    assert _diff(here, there) == {"run_id", "model.backbone_norm"}
    assert here["model"]["backbone_norm"] == "groupnorm"
    assert here["run_id"] == f"{model}_gn" and here["seed"] == seed
    load_config(path)


@pytest.mark.parametrize("model,seed", EXTRA)
def test_extra_seed_differs_in_seed_only(model, seed):
    path = P2 / f"{model}_seed{seed}.yaml"
    here = yaml.safe_load(path.read_text())
    there = yaml.safe_load((CONFIGS / f"{model}.yaml").read_text())
    assert _diff(here, there) == {"seed"}
    assert here["seed"] == seed
    load_config(path)


def test_no_phase2_config_collides_with_another_or_with_phase1():
    seen = {}
    for path in [*sorted(CONFIGS.glob("*.yaml")), *sorted(P2.glob("*.yaml"))]:
        doc = yaml.safe_load(path.read_text())
        if "run_id" not in doc or "seed" not in doc or "model" not in doc:
            continue
        key = f"{doc['run_id']}_seed{doc['seed']}"
        assert key not in seen, f"{path.name} and {seen[key]} both write to {key}/"
        seen[key] = path.name
