"""What train_rl needs to know about a registered RL method (verl/recipe/methods/).

Read from the method's source rather than imported: the method files import verl
and torch, which the launcher should not need just to build a command line.
"""

import ast
from pathlib import Path

from pipeline.core.method_names import canonical_rl_method_name

METHODS_ROOT = Path(__file__).resolve().parents[2] / "verl" / "recipe" / "methods"

# train_rl arguments that, when given, override the RL method parameter of the same meaning.
CLI_PARAMS = {"train_batch_size": "train_batch_size", "val_batch_size": "val_batch_size",
              "learning_rate": "lr", "total_steps": "total_steps", "kl_coef": "kl_loss_coef",
              "n_samples": "n_samples", "max_prompt_length": "max_prompt_length",
              "max_response_length": "max_response_length"}


def rl_method_params(name: str) -> dict:
    """{parameter: default} of registered RL method `name` (defaults that are not
    literals map to None). Raises if no file registers it."""
    name = canonical_rl_method_name(name, warn=False)
    for path in sorted(METHODS_ROOT.glob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and any(_registers(d, name) for d in node.decorator_list):
                args = node.args.kwonlyargs
                defaults = node.args.kw_defaults
                out = {}
                for arg, default in zip(args, defaults):
                    try:
                        out[arg.arg] = ast.literal_eval(default) if default is not None else None
                    except ValueError:
                        out[arg.arg] = None
                return out
    raise ValueError(f"no RL method {name!r} is registered in {METHODS_ROOT}")


def _registers(decorator, name: str) -> bool:
    return (isinstance(decorator, ast.Call) and getattr(decorator.func, "id", None) == "register_rl_method"
            and decorator.args and isinstance(decorator.args[0], ast.Constant) and decorator.args[0].value == name)


def rows_per_group(parquet_paths: list[Path]) -> int | None:
    """Rows per problem (source_index) when every problem has the same number, else None.

    Rows of a problem must be consecutive, as create_prompts writes them."""
    import pandas as pd

    frame = pd.concat([pd.read_parquet(p, columns=["source_index"]) for p in parquet_paths])
    if frame.empty:
        return None
    index = frame["source_index"].tolist()
    runs, prev = [], object()
    for x in index:
        if x != prev:
            runs.append(0)
            prev = x
        runs[-1] += 1
    return runs[0] if len(set(runs)) == 1 and len(runs) == len(set(index)) else None
