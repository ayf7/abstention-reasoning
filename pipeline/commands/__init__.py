"""
Pipeline commands - re-exports all commands for convenient access.

Usage:
    from pipeline import commands
    commands.create_primitives(...)
    commands.generate(...)
    commands.train_sft(...)
"""

from .data import (
    OOD_DATASETS,
    create_ood_prompts,
    create_partitions,
    create_primitives,
    create_prompts,
    create_verification_data,
    generate_tree,
    stitch_composed_sft,
)
from .inference import analyze, combine_verifier_eval, evaluate, evaluate_runtime, generate, generate_until_target
from .chaining import chain
from .hint_targets import annotate_val, select_hint_acc_run
from .training import train_sft, train_classifier, train_rl, convert_checkpoint

__all__ = [
    # Data commands
    "create_primitives",
    "create_partitions",
    "create_prompts",
    "stitch_composed_sft",
    "create_verification_data",
    "create_ood_prompts",
    "OOD_DATASETS",
    "generate_tree",
    # Inference commands
    "generate",
    "generate_until_target",
    "evaluate",
    "evaluate_runtime",
    "chain",
    "annotate_val",
    "select_hint_acc_run",
    "combine_verifier_eval",
    "analyze",
    # Training commands
    "train_sft",
    "train_classifier",
    "train_rl",
    "convert_checkpoint",
]
