"""Frozen input contract and source for planned-reference PPO."""

VERSION = "planned-reference-v1"
DIMENSIONS = 30
YAW_VERSION = "planned-reference-yaw-v2"
YAW_DIMENSIONS = 32
YAW_LOOKAHEAD_S = .20
WIDTHS = {VERSION: DIMENSIONS, YAW_VERSION: YAW_DIMENSIONS}
LOOKAHEAD_S = 0.30
DEFAULT_STEPS = 256_000_000
LEARNING_RATE = 3e-6
SOURCE_RUN = "20261214T113824Z-ppo-ca9e80f6bf"
SOURCE_CHECKPOINT = "00000005-000042393600"
SOURCE_STEP = 42_393_600
SOURCE_MODEL_SHA256 = "6c98036bdd67806fb9268033d3c3ccb35098db98cbba23254506fb8c05673375"


def defaults():
    return {
        "version": VERSION,
        "dimensions": DIMENSIONS,
        "lookahead_s": LOOKAHEAD_S,
        "steps": DEFAULT_STEPS,
        "source": {
            "source_run": SOURCE_RUN,
            "checkpoint_id": SOURCE_CHECKPOINT,
            "step": SOURCE_STEP,
            "source_model_sha256": SOURCE_MODEL_SHA256,
        },
    }
