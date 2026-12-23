"""Read the scientific configuration independently of deployment settings."""

from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path

from .artifacts import canonical_bytes, digest
from .records import Record


@dataclass(frozen=True)
class Stage0Rules:
    root_seed: int = 42
    class_count: int = 124
    seed: int = 42
    head_min: int = 100
    medium_min: int = 20
    tail_slots_per_source: int = 4


STAGE0_RULES = Stage0Rules()
LEGACY_GENERATION = "legacy_global_g0"
ADAPTIVE_GENERATION = "adaptive_differential_r4_2"


def generation_mode(scientific):
    return scientific.get("generation", {}).get("mode", LEGACY_GENERATION)


def resolved_diffusion(scientific, condition):
    diffusion = scientific["diffusion"]
    if generation_mode(scientific) == LEGACY_GENERATION:
        return diffusion
    prompt = scientific["generation"]["prompts"][condition]
    conditions = {**diffusion["conditions"], condition: {
        **diffusion["conditions"][condition], "prompt": prompt["positive"],
    }}
    return {**diffusion, "negative": f'{diffusion["negative"]}, {prompt["negative"]}',
            "conditions": conditions}


def _validate_generation(scientific):
    if "generation" not in scientific:
        return
    generation = scientific["generation"]
    if not isinstance(generation, dict) or generation.get("mode") not in (LEGACY_GENERATION, ADAPTIVE_GENERATION):
        raise ValueError("Invalid generation mode")
    if generation["mode"] == LEGACY_GENERATION:
        if set(generation) != {"mode"}:
            raise ValueError("Legacy generation does not accept adaptive settings")
        return
    if set(generation) != {"mode", "bounds", "gamma", "tau_light", "smoothing", "grid_feather_px", "prompts"}:
        raise ValueError("Invalid adaptive generation settings")

    def number(value, minimum, maximum):
        return type(value) in (int, float) and isfinite(value) and minimum <= value <= maximum

    bounds = generation["bounds"]
    if not isinstance(bounds, dict) or set(bounds) != {"sky", "cloud", "road", "sidewalk"}:
        raise ValueError("Adaptive generation requires four semantic bounds")
    for pair in bounds.values():
        if (not isinstance(pair, list) or len(pair) != 2
                or not all(number(value, 0, 1) for value in pair) or pair[0] > pair[1]):
            raise ValueError("Invalid semantic strength bounds")
    if not number(generation["gamma"], 0, float("inf")) or generation["gamma"] == 0:
        raise ValueError("Expected positive gamma")
    boundary = generation["tau_light"]
    if not number(boundary, 0, 1) or boundary == 0 or boundary != scientific["evidence"]["light_boundary"]:
        raise ValueError("tau_light must match the evidence boundary")
    smoothing = generation["smoothing"]
    if (not isinstance(smoothing, dict) or set(smoothing) != {"alpha", "sky_steps", "road_steps"}
            or not number(smoothing["alpha"], 0, 0.25) or smoothing["alpha"] >= 0.25
            or any(type(smoothing[k]) is not int or smoothing[k] < 0 for k in ("sky_steps", "road_steps"))):
        raise ValueError("Invalid Neumann smoothing configuration")
    feather = generation["grid_feather_px"]
    if type(feather) is not int or feather <= 0:
        raise ValueError("Expected a positive grid feather radius")
    prompts = generation["prompts"]
    if not isinstance(prompts, dict) or set(prompts) != set("ABCD") or any(
        not isinstance(prompt, dict) or set(prompt) != {"positive", "negative"}
        or not all(isinstance(value, str) and value.strip() for value in prompt.values())
        for prompt in prompts.values()
    ):
        raise ValueError("Expected positive and negative prompts for all four conditions")


@dataclass(frozen=True)
class Config:
    scientific: Record
    deployment: Record
    schema_version: int = 1

    @property
    def stage0(self) -> Stage0Rules:
        split = self.scientific.get("split")
        if not isinstance(split, dict):
            raise ValueError("scientific.split must be an object")
        if unknown := split.keys() - {"seed", "head_min", "medium_min", "tail_slots_per_source"}:
            raise ValueError(f"Unknown scientific.split settings: {', '.join(sorted(unknown))}")
        values = {"root_seed": self.scientific.get("root_seed"),
                  "class_count": self.scientific.get("class_count"), **split}
        for key in Stage0Rules.__dataclass_fields__:
            expected = getattr(STAGE0_RULES, key)
            actual = values.get(key)
            if type(actual) is not int or actual != expected:
                raise ValueError(f"Stage 0 requires {key}={expected}")
        return Stage0Rules(**values)

    @property
    def fingerprint(self) -> str:
        return digest(canonical_bytes({
            "schema_version": self.schema_version, "scientific": self.scientific,
        }))


def _read_config(path):
    raw = json.loads(path.read_bytes())
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ValueError("Unsupported configuration schema")
    if set(raw) - {"schema_version", "scientific", "deployment", "extends"}:
        raise ValueError("Unknown configuration keys")
    scientific = raw.get("scientific")
    deployment = raw.get("deployment", {})
    if not isinstance(scientific, dict) or not isinstance(deployment, dict):
        raise ValueError("scientific and deployment must be objects")
    canonical_bytes(raw)
    return raw


def load_config(path: Path) -> Config:
    raw = _read_config(path)
    scientific = raw["scientific"]
    deployment = raw.get("deployment", {})
    if "extends" in raw:
        if raw["extends"] != "base.json" or path.name == "base.json" or set(scientific) != {"generation"}:
            raise ValueError("A generation profile may extend only its sibling base.json")
        base = _read_config(path.with_name("base.json"))
        if "extends" in base:
            raise ValueError("Nested configuration profiles are unsupported")
        scientific = {**base["scientific"], **scientific}
        deployment = {**base.get("deployment", {}), **deployment}
    config = Config(scientific, deployment)
    config.stage0
    _validate_generation(scientific)
    return config
