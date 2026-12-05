"""RL methods by name. Each method is one function, in its own file, that runs its training loop.

    @register_rl_method("hint_reference", reward_kwargs=("forced_penalty",))
    def hint_reference(trainer, *, lr=1e-6, n_samples=16, forced_penalty=0.1, ...):
        for step in trainer.steps():
            ...

Every setting a method uses is a keyword parameter, and its default is the method's
value. A run changes one with `+method.params.<name>=<value>`; a name the function
does not take is an error. A few params fall back to the verl config key that sets the
same thing on the PPO trainer (FROM_CONFIG below), so e.g.
`algorithm.norm_adv_by_std_in_grpo=False` keeps working. Some settings are read when verl builds its workers,
before the loop starts (ENGINE below, plus the reward kwargs a method declares), so
apply() writes them into the verl config first.
"""
import inspect

from omegaconf import OmegaConf, open_dict

REGISTRY = {}

# Pre-rename RL method names (see pipeline/core/method_names.py), accepted by apply().
LEGACY_NAMES = {"baseline": "no_hint_reference", "method_ac": "hint_reference",
                "method_b": "sys_2_continue", "abstain_grpo": "system_2_rollback"}

# Parameter name -> the verl config keys it sets.
ENGINE = {
    "train_batch_size": ("data.train_batch_size", "actor_rollout_ref.actor.ppo_mini_batch_size"),
    "val_batch_size": ("data.val_batch_size",),
    "lr": ("actor_rollout_ref.actor.optim.lr",),
    "n_samples": ("actor_rollout_ref.rollout.n",),
    "total_steps": ("trainer.total_training_steps",),
    "kl_loss_coef": ("actor_rollout_ref.actor.kl_loss_coef",),
    "max_prompt_length": ("data.max_prompt_length",),
    "max_response_length": ("data.max_response_length",),
    "think_budget": ("actor_rollout_ref.rollout.think_budget",),
    "answer_budget": ("actor_rollout_ref.rollout.answer_budget",),
    "reward_function": ("custom_reward_function.name",),
    # Hint loop (verl/workers/rollout/hint_loop.py), which answer forcing also runs through.
    "allow_hint": ("allow_hint",),
    "max_hints": ("actor_rollout_ref.rollout.max_hints",),
    "max_turns": ("actor_rollout_ref.rollout.max_turns",),
    "nested_request": ("actor_rollout_ref.rollout.nested_request",),
    # Self-abstention: rows per problem kept together in a batch, and branches per abstaining rollout.
    "group_size": ("data.group_size",),
    "abstain_branches": ("actor_rollout_ref.rollout.abstain_branches",),
    "force_commit": ("actor_rollout_ref.rollout.abstain_force_commit",),
    "norm_adv_by_std": ("algorithm.norm_adv_by_std_in_grpo",),
}

# Parameter name -> the verl config key it takes its value from when the run does not set it.
FROM_CONFIG = {
    "norm_adv_by_std": "algorithm.norm_adv_by_std_in_grpo",
}


def register_rl_method(name: str, reward_kwargs: tuple[str, ...] = ()):
    """Register `fn(trainer, **params)` as RL method `name`; `reward_kwargs` are params passed to the reward function."""
    def wrap(fn):
        if name in REGISTRY:
            raise ValueError(f"RL method {name!r} is registered twice")
        params = inspect.signature(fn).parameters
        if missing := [k for k in reward_kwargs if k not in params]:
            raise ValueError(f"{name}: reward_kwargs {missing} are not parameters of {fn.__name__}")
        REGISTRY[name] = (fn, tuple(reward_kwargs))
        return fn
    return wrap


def apply(config) -> tuple:
    """(fn, params) for config.method, after writing the params verl reads at startup into config."""
    import recipe.methods  # noqa: F401  registers every method file

    name = config.method.name
    if name in LEGACY_NAMES:
        print(f"Note: RL method {name!r} is now {LEGACY_NAMES[name]!r}; using {LEGACY_NAMES[name]}.")
        name = LEGACY_NAMES[name]
        with open_dict(config):
            config.method.name = name
    if name not in REGISTRY:
        raise ValueError(f"unknown RL method {name!r}; registered: {sorted(REGISTRY)}")
    fn, reward_kwargs = REGISTRY[name]
    signature = {k: p for k, p in inspect.signature(fn).parameters.items() if k != "trainer"}
    given = dict(config.method.get("params") or {})
    if unknown := sorted(set(given) - set(signature)):
        raise ValueError(f"{name} has no parameters {unknown}; it takes {sorted(signature)}")
    params = {k: given[k] if k in given else _from_config(config, k, p.default) for k, p in signature.items()}
    if missing := [k for k, v in params.items() if v is inspect.Parameter.empty]:
        raise ValueError(f"{name} needs values for {missing}")

    with open_dict(config):
        for k, v in params.items():
            for key in ENGINE.get(k, ()):
                _set(config, key, v)
            if k in reward_kwargs:
                _set(config, f"custom_reward_function.reward_kwargs.{k}", v)
        config.method.params = params  # what ran, in the logged config
    return fn, params


def _from_config(config, param: str, default):
    if param not in FROM_CONFIG:
        return default
    value = OmegaConf.select(config, FROM_CONFIG[param], default=None)
    return default if value is None else value


def _set(config, dotted: str, value) -> None:
    *path, last = dotted.split(".")
    node = config
    for part in path:
        if part not in node or node[part] is None:
            node[part] = {}
        node = node[part]
    node[last] = value
