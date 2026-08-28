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

REQUIRED_FILE_SET = set(REQUIRED_FILES)

UNSAFE_EXTENSIONS = {
    ".bin",
    ".pt",
    ".pth",
    ".pkl",
    ".pickle",
}

MAX_SAFE_INTEGER = 9007199254740991

MANIFEST_FIELDS = [
    "baseRevision",
    "task",
    "datasetDigest",
    "codeDigest",
    "trainingConfigDigest",
    "modelArtifactDigest",
    "evaluationArtifactDigest",
]

CARD_FIELDS = [
    "task",
    "baseRevision",
    "datasetDigest",
    "modelArtifactDigest",
    "license",
    "intendedUse",
    "limitations",
]

MODEL_CARD_PREFIX = "<!-- tds-model-card "
MODEL_CARD_SUFFIX = "-->"


# ============================================================
# BASIC HELPERS
# ============================================================

def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def utf8_encode(value: str) -> bytes:
    return value.encode("utf-8")


def nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and len(value) > 0


def safe_integer(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 1
        and value <= MAX_SAFE_INTEGER
    )


def add(violations: list[str], code: str):
    violations.append(code)


def finish_violations(violations: list[str]) -> list[str]:
    return sorted(
        set(violations),
        key=lambda x: x.encode("utf-8")
    )


def compact_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


# ============================================================
# INPUT VALIDATION
# ============================================================

def valid_top_level(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False

    if "policy" not in payload:
        return False

    if not isinstance(payload["policy"], dict):
        return False

    if "files" not in payload:
        return False

    if not isinstance(payload["files"], dict):
        return False

    return True


# ============================================================
# POLICY
# ============================================================

def validate_policy(
    policy: dict,
    violations: list[str],
):
    required_slices = policy.get("requiredSlices")

    valid = True

    if not isinstance(required_slices, list):
        valid = False
    else:
        if len(required_slices) == 0:
            valid = False

        for value in required_slices:
            if not isinstance(value, str):
                valid = False
            elif len(value) == 0:
                valid = False

        if len(set(required_slices)) != len(required_slices):
            valid = False

    for field in [
        "license",
        "intendedUse",
        "limitations",
    ]:
        if not nonempty_string(policy.get(field)):
            valid = False

    if not valid:
        add(violations, "INVALID_POLICY")


# ============================================================
# FILE VALIDATION
# ============================================================

def normalize_files(
    files: dict,
    violations: list[str],
) -> dict[str, str]:

    result = {}

    for filename, content in files.items():

        # JSON object property names should be strings.
        if not isinstance(filename, str):
            add(violations, "UNTRACKED_FILE")
            continue

        # The assignment requires every file to be represented
        # by a UTF-8 string.
        if not isinstance(content, str):
            add(
                violations,
                f"INVALID_FILE:{filename}",
            )
            continue

        # Explicitly verify that both filename and content can
        # be represented as UTF-8.
        try:
            filename.encode("utf-8")
            content.encode("utf-8")
        except UnicodeEncodeError:
            add(
                violations,
                f"INVALID_FILE:{filename}",
            )
            continue

        result[filename] = content

    return result


def check_required_files(
    files: dict[str, str],
    violations: list[str],
):
    for filename in REQUIRED_FILES:
        if filename not in files:
            add(
                violations,
                f"MISSING_FILE:{filename}",
            )


def check_extra_files(
    files: dict[str, str],
    violations: list[str],
):
    for filename in files:
        if filename not in REQUIRED_FILE_SET:
            add(
                violations,
                "UNTRACKED_FILE",
            )


def check_unsafe_weights(
    files: dict[str, str],
    violations: list[str],
):
    for filename in files:
        lower = filename.lower()

        for extension in UNSAFE_EXTENSIONS:
            if lower.endswith(extension):
                add(
                    violations,
                    "UNSAFE_WEIGHTS",
                )
                break


# ============================================================
# INVENTORY
# ============================================================

def build_computed_inventory(
    files: dict[str, str],
) -> list[OrderedDict]:

    entries = []

    for filename in files:

        # inventory.json describes every other file,
        # so it must never list itself.
        if filename == "inventory.json":
            continue

        content = files[filename]

        # Exact UTF-8 representation.
        data = content.encode("utf-8")

        entry = OrderedDict()
        entry["name"] = filename
        entry["bytes"] = len(data)
        entry["sha256"] = hashlib.sha256(data).hexdigest()

        entries.append(entry)

    # IMPORTANT:
    # Sorting is by UTF-8 encoded filename bytes.
    entries.sort(
        key=lambda entry: entry["name"].encode("utf-8")
    )

    return entries


def validate_inventory(
    files: dict[str, str],
    violations: list[str],
) -> str:

    # This is ALWAYS independently recomputed.
    computed = build_computed_inventory(files)

    # inventoryDigest is based on the exact compact JSON
    # representation of the recomputed inventory.
    digest_bytes = json.dumps(
        computed,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    inventory_digest = hashlib.sha256(
        digest_bytes
    ).hexdigest()

    if "inventory.json" not in files:
        return inventory_digest

    raw_inventory = files["inventory.json"]

    try:
        supplied = json.loads(
            raw_inventory,
            object_pairs_hook=OrderedDict,
        )
    except Exception:
        add(
            violations,
            "INVALID_JSON:inventory.json",
        )
        return inventory_digest

    valid = True

    # Must be an array.
    if not isinstance(supplied, list):
        valid = False
    else:

        # Every entry must be an object.
        for entry in supplied:

            if not isinstance(entry, dict):
                valid = False
                continue

            # EXACT key order.
            if list(entry.keys()) != [
                "name",
                "bytes",
                "sha256",
            ]:
                valid = False
                continue

            # Exact types.
            if not isinstance(entry["name"], str):
                valid = False

            if (
                not isinstance(entry["bytes"], int)
                or isinstance(entry["bytes"], bool)
                or entry["bytes"] < 0
            ):
                valid = False

            if not isinstance(
                entry["sha256"],
                str,
            ):
                valid = False

            # SHA-256 must be exactly 64 lowercase hex chars.
            if (
                isinstance(entry["sha256"], str)
                and re.fullmatch(
                    r"[0-9a-f]{64}",
                    entry["sha256"],
                ) is None
            ):
                valid = False

        # Names must be sorted by UTF-8 bytes.
        if valid:
            supplied_names = [
                entry["name"]
                for entry in supplied
            ]

            expected_sorted_names = sorted(
                supplied_names,
                key=lambda name: name.encode("utf-8"),
            )

            if supplied_names != expected_sorted_names:
                valid = False

        # Exact equality against our independently
        # reconstructed inventory.
        if supplied != computed:
            valid = False

    if not valid:
        add(
            violations,
            "INVENTORY_MISMATCH",
        )

    return inventory_digest


# ============================================================
# JSON PARSING
# ============================================================

def parse_json(
    files: dict[str, str],
    filename: str,
    violations: list[str],
):
    if filename not in files:
        return None

    try:
        return json.loads(
            files[filename],
            object_pairs_hook=OrderedDict,
        )
    except Exception:
        add(
            violations,
            f"INVALID_JSON:{filename}",
        )
        return None


# ============================================================
# ADAPTER CONFIG
# ============================================================

def validate_adapter_config(
    config: Any,
    violations: list[str],
):

    if not isinstance(config, dict):
        add(
            violations,
            "INVALID_ADAPTER_CONFIG",
        )
        return

    r = config.get("r")
    target_modules = config.get(
        "target_modules"
    )

    valid = True

    if not safe_integer(r):
        valid = False

    if not isinstance(
        target_modules,
        list,
    ):
        valid = False
    else:

        if len(target_modules) == 0:
            valid = False

        for item in target_modules:
            if (
                not isinstance(item, str)
                or len(item) == 0
            ):
                valid = False

        if len(set(target_modules)) != len(
            target_modules
        ):
            valid = False

    if not valid:
        add(
            violations,
            "INVALID_ADAPTER_CONFIG",
        )


# ============================================================
# TRAINING MANIFEST
# ============================================================

def validate_manifest(
    manifest: Any,
    violations: list[str],
):

    if not isinstance(manifest, dict):
        add(
            violations,
            "INVALID_TRAINING_MANIFEST",
        )
        return None

    # Missing fields get their own violation.
    for field in MANIFEST_FIELDS:
        if field not in manifest:
            add(
                violations,
                f"MISSING_MANIFEST_FIELD:{field}",
            )

    # Check non-empty string fields.
    for field in [
        "task",
        "datasetDigest",
        "codeDigest",
        "trainingConfigDigest",
        "modelArtifactDigest",
        "evaluationArtifactDigest",
    ]:
        if field in manifest:
            if not nonempty_string(
                manifest[field]
            ):
                add(
                    violations,
                    "INVALID_TRAINING_MANIFEST",
                )

    # baseRevision must be exactly 40 lowercase hex chars.
    if "baseRevision" in manifest:

        revision = manifest["baseRevision"]

        if (
            not isinstance(revision, str)
            or re.fullmatch(
                r"[0-9a-f]{40}",
                revision,
            ) is None
        ):
            add(
                violations,
                "MUTABLE_BASE_REVISION",
            )

    return manifest


# ============================================================
# MODEL ARTIFACT
# ============================================================

def calculate_model_digest(
    files: dict[str, str],
) -> str | None:

    if "adapter_model.safetensors" not in files:
        return None

    data = files[
        "adapter_model.safetensors"
    ].encode("utf-8")

    return hashlib.sha256(data).hexdigest()


def check_model_digest(
    actual_digest: str | None,
    manifest: Any,
    violations: list[str],
):

    if actual_digest is None:
        return

    if not isinstance(manifest, dict):
        return

    if "modelArtifactDigest" not in manifest:
        return

    expected = manifest[
        "modelArtifactDigest"
    ]

    if (
        isinstance(expected, str)
        and expected != actual_digest
    ):
        add(
            violations,
            "MODEL_ARTIFACT_MISMATCH",
        )


# ============================================================
# EVALUATION ARTIFACT DIGEST
# ============================================================

def calculate_evaluation_digest(
    files: dict[str, str],
) -> str | None:

    if "evaluation.json" not in files:
        return None

    data = files[
        "evaluation.json"
    ].encode("utf-8")

    return hashlib.sha256(data).hexdigest()


def check_evaluation_artifact_digest(
    actual_digest: str | None,
    manifest: Any,
    violations: list[str],
):

    if actual_digest is None:
        return

    if not isinstance(manifest, dict):
        return

    if (
        "evaluationArtifactDigest"
        not in manifest
    ):
        return

    expected = manifest[
        "evaluationArtifactDigest"
    ]

    if (
        isinstance(expected, str)
        and expected != actual_digest
    ):
        add(
            violations,
            "EVALUATION_ARTIFACT_MISMATCH",
        )


# ============================================================
# EVALUATION
# ============================================================

def valid_score(value: Any) -> bool:

    if isinstance(value, bool):
        return False

    if not isinstance(
        value,
        (int, float),
    ):
        return False

    try:
        value = float(value)
    except Exception:
        return False

    return (
        math.isfinite(value)
        and 0.0 <= value <= 1.0
    )


def validate_evaluation(
    evaluation: Any,
    policy: dict,
    actual_model_digest: str | None,
    violations: list[str],
):

    if not isinstance(evaluation, dict):
        add(
            violations,
            "INVALID_EVALUATION",
        )
        return

    # Evaluation must explicitly bind to the model.
    evaluation_digest = evaluation.get(
        "modelArtifactDigest"
    )

    if (
        actual_model_digest is not None
        and evaluation_digest
        != actual_model_digest
    ):
        add(
            violations,
            "EVALUATION_DIGEST_MISMATCH",
        )

    # Aggregate.
    if "aggregate" not in evaluation:
        add(
            violations,
            "INVALID_AGGREGATE",
        )
    elif not valid_score(
        evaluation["aggregate"]
    ):
        add(
            violations,
            "INVALID_AGGREGATE",
        )

    slices = evaluation.get("slices")

    required_slices = policy.get(
        "requiredSlices",
        [],
    )

    for slice_name in required_slices:

        if (
            not isinstance(slices, dict)
            or slice_name not in slices
        ):
            add(
                violations,
                f"MISSING_SLICE:{slice_name}",
            )
            continue

        if not valid_score(
            slices[slice_name]
        ):
            add(
                violations,
                f"SLICE_RANGE:{slice_name}",
            )


# ============================================================
# MODEL CARD
# ============================================================

def locate_model_cards(
    readme: str,
):

    results = []
    position = 0

    while True:

        start = readme.find(
            MODEL_CARD_PREFIX,
            position,
        )

        if start == -1:
            break

        payload_start = (
            start
            + len(MODEL_CARD_PREFIX)
        )

        end = readme.find(
            MODEL_CARD_SUFFIX,
            payload_start,
        )

        results.append(
            {
                "start": start,
                "payload_start": payload_start,
                "end": end,
            }
        )

        if end == -1:
            break

        position = (
            end
            + len(MODEL_CARD_SUFFIX)
        )

    return results


def validate_model_card(
    files: dict[str, str],
    policy: dict,
    manifest: Any,
    violations: list[str],
):

    if "README.md" not in files:
        return

    readme = files["README.md"]

    markers = locate_model_cards(
        readme
    )

    # ZERO markers:
    # both codes are required.
    if len(markers) == 0:
        add(
            violations,
            "MODEL_CARD_COUNT",
        )
        add(
            violations,
            "MISSING_MODEL_CARD",
        )
        return

    # MULTIPLE markers:
    # only MODEL_CARD_COUNT.
    if len(markers) > 1:
        add(
            violations,
            "MODEL_CARD_COUNT",
        )
        return

    marker = markers[0]

    if marker["end"] == -1:
        add(
            violations,
            "INVALID_MODEL_CARD",
        )
        return

    payload = readme[
        marker["payload_start"]:
        marker["end"]
    ].strip()

    try:
        card = json.loads(
            payload,
            object_pairs_hook=OrderedDict,
        )
    except Exception:
        add(
            violations,
            "INVALID_MODEL_CARD",
        )
        return

    if not isinstance(card, dict):
        add(
            violations,
            "INVALID_MODEL_CARD",
        )
        return

    mismatch = False

    # Manifest-derived fields.
    if isinstance(manifest, dict):

        manifest_fields = [
            "task",
            "baseRevision",
            "datasetDigest",
            "modelArtifactDigest",
        ]

        for field in manifest_fields:

            if field not in card:
                mismatch = True
            elif card[field] != manifest.get(
                field
            ):
                mismatch = True

    else:
        mismatch = True

    # Policy-derived fields.
    policy_fields = [
        "license",
        "intendedUse",
        "limitations",
    ]

    for field in policy_fields:

        if field not in card:
            mismatch = True
        elif card[field] != policy.get(
            field
        ):
            mismatch = True

    if mismatch:
        add(
            violations,
            "MODEL_CARD_MISMATCH",
        )


# ============================================================
# MAIN ENDPOINT
# ============================================================

@app.post("/verify-bundle")
async def verify_bundle(payload: Any):

    # --------------------------------------------------------
    # INPUT
    # --------------------------------------------------------

    if not valid_top_level(payload):
        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            },
        )

    policy = payload["policy"]
    raw_files = payload["files"]

    violations: list[str] = []

    # --------------------------------------------------------
    # POLICY
    # --------------------------------------------------------

    validate_policy(
        policy,
        violations,
    )

    # --------------------------------------------------------
    # FILES
    # --------------------------------------------------------

    files = normalize_files(
        raw_files,
        violations,
    )

    check_required_files(
        files,
        violations,
    )

    check_extra_files(
        files,
        violations,
    )

    check_unsafe_weights(
        files,
        violations,
    )

    # --------------------------------------------------------
    # INVENTORY
    # --------------------------------------------------------

    inventory_digest = validate_inventory(
        files,
        violations,
    )

    # --------------------------------------------------------
    # ADAPTER CONFIG
    # --------------------------------------------------------

    if "adapter_config.json" in files:

        config = parse_json(
            files,
            "adapter_config.json",
            violations,
        )

        if config is not None:
            validate_adapter_config(
                config,
                violations,
            )

    # --------------------------------------------------------
    # TRAINING MANIFEST
    # --------------------------------------------------------

    manifest = None

    if "training_manifest.json" in files:

        manifest = parse_json(
            files,
            "training_manifest.json",
            violations,
        )

        if manifest is not None:
            manifest = validate_manifest(
                manifest,
                violations,
            )

    # --------------------------------------------------------
    # MODEL ARTIFACT
    # --------------------------------------------------------

    actual_model_digest = (
        calculate_model_digest(files)
    )

    check_model_digest(
        actual_model_digest,
        manifest,
        violations,
    )

    # --------------------------------------------------------
    # EVALUATION ARTIFACT
    # --------------------------------------------------------

    actual_evaluation_digest = (
        calculate_evaluation_digest(files)
    )

    check_evaluation_artifact_digest(
        actual_evaluation_digest,
        manifest,
        violations,
    )

    # --------------------------------------------------------
    # EVALUATION
    # --------------------------------------------------------

    if "evaluation.json" in files:

        evaluation = parse_json(
            files,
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

    # --------------------------------------------------------
    # MODEL CARD
    # --------------------------------------------------------

    validate_model_card(
        files,
        policy,
        manifest,
        violations,
    )

    # --------------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------------

    violations = finish_violations(
        violations
    )

    if len(violations) == 0:
        decision = "admit"
    else:
        decision = "reject"

    # EXACTLY three fields.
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