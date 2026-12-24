"""Validation and JSON round-trip tests for run manifests."""

import pytest
from pydantic import ValidationError

from dlens.schemas._run_manifest import RunManifest


@pytest.fixture
def manifest_data():
    return {
        "schema_version": 1,
        "created_at": "2026-12-23T00:00:00+00:00",
        "hardware": {"cpu_count": 1},
        "planner_seed": 0,
        "datasets": {
            "train": {
                "dataset": {
                    "root": "data/train",
                    "class_names": ["no_sub", "cdm"],
                    "image_shape": [64, 64],
                },
                "sha256": "a" * 64,
            }
        },
        "training_runs": [{"iteration": 0}],
        "artifacts": [
            {
                "iteration": 0,
                "kind": "checkpoint",
                "path": "model.pt",
                "weights_sha256": "b" * 64,
            }
        ],
        "stage_records": [{"stage": "train", "path": "train.json", "sha256": "c" * 64}],
    }


@pytest.mark.parametrize(
    "loc, value, error_type",
    [
        (("hardware", "cpu_count"), 0, "greater_than_equal"),
        (("datasets", "train", "sha256"), "not-a-digest", "string_pattern_mismatch"),
        (("training_runs", 0, "iteration"), -1, "greater_than_equal"),
        (("artifacts", 0, "iteration"), -1, "greater_than_equal"),
        (("artifacts", 0, "kind"), "", "string_too_short"),
        (("artifacts", 0, "path"), "", "string_too_short"),
        (("artifacts", 0, "weights_sha256"), "B" * 64, "string_pattern_mismatch"),
        (("stage_records", 0, "stage"), "", "string_too_short"),
        (("stage_records", 0, "path"), "", "string_too_short"),
        (("stage_records", 0, "sha256"), "c" * 63, "string_pattern_mismatch"),
        (("schema_version",), 0, "greater_than_equal"),
        (("created_at",), "", "string_too_short"),
        (("planner_seed",), -1, "greater_than_equal"),
        (("planer_seed",), 3, "extra_forbidden"),
    ],
)
def test_run_manifest_rejects_invalid_field(manifest_data, loc, value, error_type):
    parent = manifest_data
    for key in loc[:-1]:
        parent = parent[key]
    parent[loc[-1]] = value

    with pytest.raises(ValidationError) as exc:
        RunManifest.model_validate(manifest_data)

    error = exc.value.errors()[0]
    assert error["loc"] == loc
    assert error["type"] == error_type


def test_run_manifest_accepts_boundaries_and_optional_nulls(manifest_data):
    manifest = RunManifest.model_validate(manifest_data)
    assert manifest.hardware.cpu_count == 1
    assert manifest.schema_version == 1
    assert manifest.planner_seed == 0
    assert manifest.training_runs[0].iteration == 0
    assert manifest.artifacts[0].iteration == 0
    assert manifest.datasets["train"].sha256 == "a" * 64
    assert manifest.artifacts[0].weights_sha256 == "b" * 64
    assert manifest.stage_records[0].sha256 == "c" * 64

    manifest_data["hardware"]["cpu_count"] = None
    manifest_data["planner_seed"] = None
    manifest_data["datasets"]["train"]["sha256"] = None
    manifest_data["artifacts"][0]["weights_sha256"] = None
    nullable = RunManifest.model_validate(manifest_data)
    assert nullable.hardware.cpu_count is None
    assert nullable.planner_seed is None
    assert nullable.datasets["train"].sha256 is None
    assert nullable.artifacts[0].weights_sha256 is None


def test_run_manifest_json_round_trip(manifest_data):
    manifest = RunManifest.model_validate(manifest_data)
    assert RunManifest.model_validate_json(manifest.model_dump_json()) == manifest
