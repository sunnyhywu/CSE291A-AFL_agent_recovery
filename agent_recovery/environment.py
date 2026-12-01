"""Batch-one ALFWorld adapter; the workflow also accepts fake adapters in tests."""
from dataclasses import dataclass
from importlib.metadata import version
import os
from pathlib import Path
import random
from typing import Protocol


@dataclass(frozen=True)
class Frame:
    text: str
    commands: tuple[str, ...]
    gamefile: str
    score: float = 0.0
    done: bool = False
    won: bool = False
    oracle_commands: tuple[str, ...] | None = None


class Environment(Protocol):
    def describe(self) -> dict: ...
    def reset(self) -> Frame: ...
    def step(self, command: str) -> Frame: ...
    def close(self) -> None: ...


SPLITS = {'train': 'train', 'valid_seen': 'eval_in_distribution',
          'valid_unseen': 'eval_out_of_distribution'}


class AlfworldEnvironment:
    def __init__(self, config_path: Path, seed=42, max_steps=150, gamefile=None,
                 task_types=(1,), oracle_hints=True, split='train', game_index=0,
                 episode_steps=None, facts=False):
        """`episode_steps` is how many commands the simulator accepts before it ends the
        episode (default `max_steps`). Commands after the end are ignored, so a recovery that
        undoes actions in the same episode (compensation) needs a larger budget than the
        workflow's step limit, which still bounds the agents.

        With `facts`, the simulator also reports its world state as PDDL facts (`facts()`),
        which agents never see; experiments use it to change the world and check the result."""
        import numpy as np
        import textworld
        import textworld.gym
        import yaml
        from alfworld.agents.environment import get_environment
        from alfworld.agents.environment.alfred_tw_env import (
            AlfredDemangler, AlfredInfos, AlfredExpert)

        if split not in SPLITS:
            raise ValueError(f'split must be one of {", ".join(SPLITS)}')
        self.seed, self.oracle_hints, self.split = seed, oracle_hints, split
        self.config = yaml.safe_load(config_path.read_text())
        self.config['env'].update(type='AlfredTWEnv', domain_randomization=False,
                                  task_types=list(task_types), expert_type='handcoded')
        self.config['general'].update(use_cuda=False, random_seed=seed, training_method='dagger')
        self.config['dagger']['training']['max_nb_steps_per_episode'] = max_steps
        # Apply the game selection after sorting, independently of filesystem traversal order.
        self.config['dataset']['num_train_games'] = -1
        self.config['dataset']['num_eval_games'] = -1
        owner = get_environment('AlfredTWEnv')(self.config, train_eval=SPLITS[split])
        games = sorted(str(Path(p).resolve()) for p in owner.game_files)
        if gamefile is not None:
            selected = str(gamefile.resolve())
            if selected not in games:
                raise ValueError('Gamefile must be an eligible game in --split for --task-types')
        elif 0 <= game_index < len(games):
            selected = games[game_index]
        elif games:
            raise ValueError(f'game_index must be in [0, {len(games)}) for this split')
        else:
            raise RuntimeError('No games found; check ALFWORLD_DATA and run alfworld-download')
        self.gamefile, self.game_index = selected, games.index(selected)
        random.seed(seed)
        np.random.seed(seed)
        wrappers = [AlfredDemangler(shuffle=False), AlfredInfos]
        extras = ['gamefile']
        if oracle_hints:
            wrappers.append(AlfredExpert)
            extras.append('expert_plan')
        env_id = textworld.gym.register_games(
            [selected], textworld.EnvInfos(won=True, admissible_commands=True, facts=facts,
                                           extras=extras),
            batch_size=1, asynchronous=False, max_episode_steps=episode_steps or max_steps,
            wrappers=wrappers)
        self.env = textworld.gym.make(env_id)
        self.env.seed(seed)
        self.last_facts: list[str] | None = None

    def describe(self):
        return {'backend': 'alfworld', 'alfworld_version': version('alfworld'),
                'config': self.config, 'gamefile': self.gamefile,
                'split': self.split, 'game_index': self.game_index, 'oracle_hints': self.oracle_hints,
                'python_hash_seed': os.environ.get('PYTHONHASHSEED', 'unset')}

    def facts(self) -> list[str]:
        """The world state after the last reset or step, e.g. 'inreceptacle(apple 1: object,
        countertop 1: receptacle)'; requires `facts=True`."""
        if self.last_facts is None:
            raise RuntimeError('Create the environment with facts=True to read world facts')
        return list(self.last_facts)

    def _frame(self, obs, info, score=0.0, done=False):
        if 'facts' in info:
            self.last_facts = sorted(str(f) for f in info['facts'][0])
        return Frame(text=str(obs[0]), commands=tuple(info['admissible_commands'][0]),
                     gamefile=str(info['extra.gamefile'][0]), score=float(score),
                     done=bool(done), won=bool(info.get('won', [False])[0]),
                     oracle_commands=tuple(info['extra.expert_plan'][0]) if self.oracle_hints else None)

    def reset(self):
        obs, info = self.env.reset()
        return self._frame(obs, info)

    def step(self, command):
        obs, scores, dones, info = self.env.step([command])
        return self._frame(obs, info, scores[0], dones[0])

    def close(self):
        self.env.close()
