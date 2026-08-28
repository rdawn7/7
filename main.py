import hashlib
import json
import math
import re
from collections import OrderedDict
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse

app = FastAPI()


REQUIRED_FILES = [
    "README.md",
    "training_manifest.json",
    "evaluation.json",
    "inventory.json",
    "adapter_model.safetensors",
    "adapter_config.json",
]

UNSAFE_EXTENSIONS = {
    ".bin",
    ".pt",
    ".pth",
    ".pkl",
    ".pickle",
}

MAX_SAFE_INTEGER = 9007199254740991

MODEL_CARD_PREFIX = "<!-- tds-model-card "
MODEL_CARD_SUFFIX = "-->"

MANIFEST_REQUIRED_FIELDS = [
    "baseRevision",
    "task",
    "datasetDigest",
    "codeDigest",
    "trainingConfigDigest",
    "modelArtifactDigest",
    "evaluationArtifactDigest",
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def utf8_bytes(value: str) -> bytes:
    return value.encode("utf-8")


def is_nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and len(value) > 0


def is_safe_integer(value: Any) -> bool:
    # bool is technically an int in Python, so explicitly reject it.
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 1 <= value <= MAX_SAFE_INTEGER
    )


def add_violation(violations: list[str], code: str) -> None:
    violations.append(code)


def sorted_unique_violations(violations: list[str]) -> list[str]:
    return sorted(
        set(violations),
        key=lambda value: value.encode("utf-8"),
    )


def parse_json_file(
    files: dict[str, str],
    filename: str,
    violations: list[str],
):
    if filename not in files:
        return None

    try:
        # object_pairs_hook preserves JSON object key order.
        return json.loads(
            files[filename],
            object_pairs_hook=OrderedDict,
        )
    except Exception:
        add_violation(violations, f"INVALID_JSON:{filename}")
        return None


def validate_policy(policy: Any, violations: list[str]) -> None:
    if not isinstance(policy, dict):
        add_violation(violations, "INVALID_POLICY")
        return

    required_slices = policy.get("requiredSlices")
    license_value = policy.get("license")
    intended_use = policy.get("intendedUse")
    limitations = policy.get("limitations")

    valid = True

    if not isinstance(required_slices, list):
        valid = False
    else:
        if len(required_slices) == 0:
            valid = False
        elif any(
            not isinstance(x, str) or len(x) == 0
            for x in required_slices
        ):
            valid = False
        elif len(set(required_slices)) != len(required_slices):
            valid = False

    if not is_nonempty_string(license_value):
        valid = False

    if not is_nonempty_string(intended_use):
        valid = False

    if not is_nonempty_string(limitations):
        valid = False

    if not valid:
        add_violation(violations, "INVALID_POLICY")


def check_required_files(
    files: Any,
    violations: list[str],
) -> None:
    if not isinstance(files, dict):
        return

    for filename in REQUIRED_FILES:
        if filename not in files:
            add_violation(
                violations,
                f"MISSING_FILE:{filename}",
            )


def check_untracked_files(
    files: dict[str, str],
    violations: list[str],
) -> None:
    required_set = set(REQUIRED_FILES)

    for filename in files.keys():
        if filename not in required_set:
            add_violation(violations, "UNTRACKED_FILE")


def check_unsafe_weights(
    files: dict[str, str],
    violations: list[str],
) -> None:
    for filename in files.keys():
        lower_name = filename.lower()

        for extension in UNSAFE_EXTENSIONS:
            if lower_name.endswith(extension):
                add_violation(violations, "UNSAFE_WEIGHTS")
                break


def compute_inventory(
    files: dict[str, str],
) -> list[OrderedDict]:
    entries = []

    for filename, content in files.items():
        if filename == "inventory.json":
            continue

        data = utf8_bytes(content)

        entry = OrderedDict()
        entry["name"] = filename
        entry["bytes"] = len(data)
        entry["sha256"] = sha256_bytes(data)

        entries.append(entry)

    entries.sort(
        key=lambda entry: entry["name"].encode("utf-8")
    )

    return entries


def compact_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


def validate_inventory(
    files: dict[str, str],
    violations: list[str],
):
    computed_inventory = compute_inventory(files)

    inventory_digest = sha256_bytes(
        compact_json(computed_inventory)
    )

    if "inventory.json" not in files:
        return inventory_digest

    supplied = parse_json_file(
        files,
        "inventory.json",
        violations,
    )

    if supplied is None:
        return inventory_digest

    inventory_valid = True

    # Must be a JSON array.
    if not isinstance(supplied, list):
        inventory_valid = False
    else:
        expected_names = [
            entry["name"]
            for entry in computed_inventory
        ]

        supplied_names = []

        for entry in supplied:
            if not isinstance(entry, dict):
                inventory_valid = False
                continue

            # Exact key order.
            if list(entry.keys()) != [
                "name",
                "bytes",
                "sha256",
            ]:
                inventory_valid = False

            if "name" in entry:
                supplied_names.append(entry["name"])

        # Must contain exactly the same number of entries.
        if len(supplied) != len(computed_inventory):
            inventory_valid = False

        # Compare the actual inventory contents.
        if supplied != computed_inventory:
            inventory_valid = False

        # Explicitly enforce UTF-8 ordering.
        if supplied_names != sorted(
            supplied_names,
            key=lambda x: x.encode("utf-8")
            if isinstance(x, str)
            else b"\xff",
        ):
            inventory_valid = False

    if not inventory_valid:
        add_violation(
            violations,
            "INVENTORY_MISMATCH",
        )

    return inventory_digest


def validate_adapter_config(
    config: Any,
    violations: list[str],
) -> None:
    if config is None:
        return

    if not isinstance(config, dict):
        add_violation(
            violations,
            "INVALID_ADAPTER_CONFIG",
        )
        return

    r = config.get("r")
    target_modules = config.get("target_modules")

    valid = True

    if not is_safe_integer(r):
        valid = False

    if not isinstance(target_modules, list):
        valid = False
    else:
        if len(target_modules) == 0:
            valid = False

        if any(
            not isinstance(x, str) or len(x) == 0
            for x in target_modules
        ):
            valid = False

        if len(set(target_modules)) != len(target_modules):
            valid = False

    if not valid:
        add_violation(
            violations,
            "INVALID_ADAPTER_CONFIG",
        )


def validate_training_manifest(
    manifest: Any,
    violations: list[str],
):
    if manifest is None:
        return None

    if not isinstance(manifest, dict):
        add_violation(
            violations,
            "INVALID_TRAINING_MANIFEST",
        )
        return None

    for field in MANIFEST_REQUIRED_FIELDS:
        if field not in manifest:
            add_violation(
                violations,
                f"MISSING_MANIFEST_FIELD:{field}",
            )

    # If required fields are absent, don't attempt normal validation
    # of those missing values.
    for field in [
        "task",
        "datasetDigest",
        "codeDigest",
        "trainingConfigDigest",
        "modelArtifactDigest",
        "evaluationArtifactDigest",
    ]:
        if field in manifest:
            if not is_nonempty_string(manifest[field]):
                add_violation(
                    violations,
                    "INVALID_TRAINING_MANIFEST",
                )

    if "baseRevision" in manifest:
        base_revision = manifest["baseRevision"]

        if (
            not isinstance(base_revision, str)
            or re.fullmatch(
                r"[0-9a-f]{40}",
                base_revision,
            )
            is None
        ):
            add_violation(
                violations,
                "MUTABLE_BASE_REVISION",
            )

    return manifest


def validate_model_artifact(
    files: dict[str, str],
    manifest: Any,
    violations: list[str],
) -> str | None:
    if "adapter_model.safetensors" not in files:
        return None

    actual_digest = sha256_bytes(
        utf8_bytes(files["adapter_model.safetensors"])
    )

    if (
        isinstance(manifest, dict)
        and "modelArtifactDigest" in manifest
        and is_nonempty_string(
            manifest["modelArtifactDigest"]
        )
    ):
        if (
            manifest["modelArtifactDigest"]
            != actual_digest
        ):
            add_violation(
                violations,
                "MODEL_ARTIFACT_MISMATCH",
            )

    return actual_digest


def validate_evaluation_artifact_digest(
    files: dict[str, str],
    manifest: Any,
    violations: list[str],
) -> str | None:
    if "evaluation.json" not in files:
        return None

    actual_digest = sha256_bytes(
        utf8_bytes(files["evaluation.json"])
    )

    if (
        isinstance(manifest, dict)
        and "evaluationArtifactDigest" in manifest
        and is_nonempty_string(
            manifest["evaluationArtifactDigest"]
        )
    ):
        if (
            manifest["evaluationArtifactDigest"]
            != actual_digest
        ):
            add_violation(
                violations,
                "EVALUATION_ARTIFACT_MISMATCH",
            )

    return actual_digest


def get_evaluation_slices(
    evaluation: dict,
):
    # Primary expected representation:
    #
    # "slices": {
    #     "critical": 0.9
    # }
    #
    # This keeps the implementation aligned with the assignment wording.
    slices = evaluation.get("slices")

    if isinstance(slices, dict):
        return slices

    return None


def validate_score(
    value: Any,
) -> bool:
    # bool must not count as a numeric score.
    if isinstance(value, bool):
        return False

    if not isinstance(value, (int, float)):
        return False

    try:
        return (
            math.isfinite(float(value))
            and 0 <= float(value) <= 1
        )
    except Exception:
        return False


def validate_evaluation(
    evaluation: Any,
    policy: Any,
    actual_model_digest: str | None,
    violations: list[str],
) -> None:
    if evaluation is None:
        return

    if not isinstance(evaluation, dict):
        add_violation(
            violations,
            "INVALID_EVALUATION",
        )
        return

    # Evaluation must bind to the actual model.
    evaluation_model_digest = evaluation.get(
        "modelArtifactDigest"
    )

    if (
        actual_model_digest is not None
        and evaluation_model_digest
        != actual_model_digest
    ):
        add_violation(
            violations,
            "EVALUATION_DIGEST_MISMATCH",
        )

    # Aggregate must exist and be finite in [0, 1].
    if "aggregate" not in evaluation:
        add_violation(
            violations,
            "INVALID_AGGREGATE",
        )
    elif not validate_score(
        evaluation["aggregate"]
    ):
        add_violation(
            violations,
            "INVALID_AGGREGATE",
        )

    # Required slices.
    required_slices = []

    if (
        isinstance(policy, dict)
        and isinstance(
            policy.get("requiredSlices"),
            list,
        )
    ):
        required_slices = policy["requiredSlices"]

    slices = get_evaluation_slices(evaluation)

    for slice_name in required_slices:
        if (
            not isinstance(slices, dict)
            or slice_name not in slices
        ):
            add_violation(
                violations,
                f"MISSING_SLICE:{slice_name}",
            )
            continue

        if not validate_score(
            slices[slice_name]
        ):
            add_violation(
                violations,
                f"SLICE_RANGE:{slice_name}",
            )


def find_model_card_markers(
    readme: str,
):
    markers = []
    position = 0

    while True:
        start = readme.find(
            MODEL_CARD_PREFIX,
            position,
        )

        if start == -1:
            break

        payload_start = (
            start + len(MODEL_CARD_PREFIX)
        )

        end = readme.find(
            MODEL_CARD_SUFFIX,
            payload_start,
        )

        markers.append(
            (
                start,
                payload_start,
                end,
            )
        )

        if end == -1:
            # Stop because there is no valid closing
            # delimiter to continue past.
            break

        position = end + len(MODEL_CARD_SUFFIX)

    return markers


def validate_model_card(
    files: dict[str, str],
    policy: Any,
    manifest: Any,
    violations: list[str],
) -> None:
    if "README.md" not in files:
        return

    readme = files["README.md"]

    markers = find_model_card_markers(readme)

    if len(markers) == 0:
        add_violation(
            violations,
            "MODEL_CARD_COUNT",
        )
        add_violation(
            violations,
            "MISSING_MODEL_CARD",
        )
        return

    if len(markers) > 1:
        add_violation(
            violations,
            "MODEL_CARD_COUNT",
        )
        return

    _, payload_start, payload_end = markers[0]

    if payload_end == -1:
        add_violation(
            violations,
            "INVALID_MODEL_CARD",
        )
        return

    payload = readme[
        payload_start:payload_end
    ].strip()

    try:
        card = json.loads(
            payload,
            object_pairs_hook=OrderedDict,
        )
    except Exception:
        add_violation(
            violations,
            "INVALID_MODEL_CARD",
        )
        return

    if not isinstance(card, dict):
        add_violation(
            violations,
            "INVALID_MODEL_CARD",
        )
        return

    expected = {}

    if isinstance(manifest, dict):
        expected["task"] = manifest.get("task")
        expected["baseRevision"] = manifest.get(
            "baseRevision"
        )
        expected["datasetDigest"] = manifest.get(
            "datasetDigest"
        )
        expected["modelArtifactDigest"] = manifest.get(
            "modelArtifactDigest"
        )

    if isinstance(policy, dict):
        expected["license"] = policy.get("license")
        expected["intendedUse"] = policy.get(
            "intendedUse"
        )
        expected["limitations"] = policy.get(
            "limitations"
        )

    required_card_fields = [
        "task",
        "baseRevision",
        "datasetDigest",
        "modelArtifactDigest",
        "license",
        "intendedUse",
        "limitations",
    ]

    mismatch = False

    for field in required_card_fields:
        if field not in card:
            mismatch = True
            continue

        if card[field] != expected.get(field):
            mismatch = True

    if mismatch:
        add_violation(
            violations,
            "MODEL_CARD_MISMATCH",
        )


@app.post("/verify-bundle")
async def verify_bundle(payload: Any):
    # ---------------------------------------------------------
    # 1. Validate top-level input.
    # ---------------------------------------------------------

    if not isinstance(payload, dict):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    if (
        "policy" not in payload
        or not isinstance(payload["policy"], dict)
        or "files" not in payload
        or not isinstance(payload["files"], dict)
    ):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    policy = payload["policy"]
    files = payload["files"]

    violations = []

    # ---------------------------------------------------------
    # 2. Validate policy.
    # ---------------------------------------------------------

    validate_policy(
        policy,
        violations,
    )

    # ---------------------------------------------------------
    # 3. Make sure all file values are UTF-8 strings.
    # ---------------------------------------------------------

    for filename, content in files.items():
        if not isinstance(filename, str):
            add_violation(
                violations,
                "UNTRACKED_FILE",
            )
            continue

        if not isinstance(content, str):
            add_violation(
                violations,
                f"INVALID_FILE:{filename}",
            )

    # Only continue with string-valued files for actual
    # verification.
    safe_files = {
        filename: content
        for filename, content in files.items()
        if isinstance(filename, str)
        and isinstance(content, str)
    }

    # ---------------------------------------------------------
    # 4. Required files.
    # ---------------------------------------------------------

    check_required_files(
        safe_files,
        violations,
    )

    # ---------------------------------------------------------
    # 5. Extra files.
    # ---------------------------------------------------------

    check_untracked_files(
        safe_files,
        violations,
    )

    # ---------------------------------------------------------
    # 6. Unsafe serialized weight files.
    # ---------------------------------------------------------

    check_unsafe_weights(
        safe_files,
        violations,
    )

    # ---------------------------------------------------------
    # 7. Inventory.
    # ---------------------------------------------------------

    inventory_digest = validate_inventory(
        safe_files,
        violations,
    )

    # ---------------------------------------------------------
    # 8. Adapter configuration.
    # ---------------------------------------------------------

    adapter_config = None

    if "adapter_config.json" in safe_files:
        adapter_config = parse_json_file(
            safe_files,
            "adapter_config.json",
            violations,
        )

        if adapter_config is not None:
            validate_adapter_config(
                adapter_config,
                violations,
            )

    # ---------------------------------------------------------
    # 9. Training manifest.
    # ---------------------------------------------------------

    manifest = None

    if "training_manifest.json" in safe_files:
        manifest = parse_json_file(
            safe_files,
            "training_manifest.json",
            violations,
        )

        if manifest is not None:
            manifest = validate_training_manifest(
                manifest,
                violations,
            )

    # ---------------------------------------------------------
    # 10. Model artifact digest.
    # ---------------------------------------------------------

    actual_model_digest = validate_model_artifact(
        safe_files,
        manifest,
        violations,
    )

    # ---------------------------------------------------------
    # 11. Evaluation artifact digest.
    # ---------------------------------------------------------

    validate_evaluation_artifact_digest(
        safe_files,
        manifest,
        violations,
    )

    # ---------------------------------------------------------
    # 12. Evaluation.
    # ---------------------------------------------------------

    evaluation = None

    if "evaluation.json" in safe_files:
        evaluation = parse_json_file(
            safe_files,
            "evaluation.json",
            violations,
        )

        if evaluation is not None:
            validate_evaluation(
                evaluation,
                policy,
                actual_model_digest,
                violations,
            )

    # ---------------------------------------------------------
    # 13. Model card.
    # ---------------------------------------------------------

    validate_model_card(
        safe_files,
        policy,
        manifest,
        violations,
    )

    # ---------------------------------------------------------
    # 14. Deduplicate + UTF-8 sort violations.
    # ---------------------------------------------------------

    violations = sorted_unique_violations(
        violations
    )

    # ---------------------------------------------------------
    # 15. Final decision.
    # ---------------------------------------------------------

    decision = (
        "admit"
        if len(violations) == 0
        else "reject"
    )

    # EXACTLY the requested response shape.
    return {
        "decision": decision,
        "violations": violations,
        "inventoryDigest": inventory_digest,
    }


@app.get("/")
async def root():
    return {
        "status": "ok",
        "endpoint": "/verify-bundle",
    }