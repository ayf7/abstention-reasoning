"""Entry point for registered RL methods: python -m recipe.methods.utils.main +method.name=<name> [+method.params.<k>=<v>] ...

Takes verl's ppo_trainer config like verl.trainer.main_ppo; the method's parameters
are written into it before anything is built, and its function replaces PPO's fit().
"""
import hydra

from recipe.methods.utils import registry
from recipe.methods.utils.trainer import MethodTrainer
from verl.trainer.main_ppo import run_ppo


@hydra.main(config_path="../../../verl/trainer/config", config_name="ppo_trainer", version_base=None)
def main(config):
    fn, params = registry.apply(config)
    run_ppo(config, trainer_cls=MethodTrainer, trainer_kwargs={"method_fn": fn, "method_params": params})


if __name__ == "__main__":
    main()
