from collections import defaultdict
import axelrod as axl
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO

# Matriz clássica de Axelrod: (ação_agente, ação_oponente) -> pontos do agente
# 0 = Cooperar (C), 1 = Trair (D)
PAYOFFS = {
    (0, 0): 3,  # R: Cooperação mútua
    (1, 0): 5,  # T: Tentação de trair
    (0, 1): 0,  # S: Cooperador explorado
    (1, 1): 1,  # P: Punição por traição mútua
}


def build_observation(history: list[tuple[int, int]], k: int) -> np.ndarray:
    """
    Constrói o vetor contínuo de entrada para a Feed-Forward Network:
    - 2*k posições: últimas k jogadas alinhadas da mais recente (t-1) para a mais antiga
      (+1.0 = Cooperar, -1.0 = Trair, 0.0 = turno inexistente no início do jogo)
    - 4 posições: estatísticas globais contínuas da partida atual
    """
    obs = np.zeros(2 * k + 4, dtype=np.float32)

    recent = history[-k:]
    # reversed() garante que os índices 0 e 1 sejam SEMPRE a última rodada (t-1)
    for i, (agent_act, opp_act) in enumerate(reversed(recent)):
        obs[2 * i] = 1.0 if agent_act == 0 else -1.0
        obs[2 * i + 1] = 1.0 if opp_act == 0 else -1.0

    total_turns = len(history)
    if total_turns == 0:
        obs[2 * k] = 1.0      # Taxa de cooperação do oponente (início otimista)
        obs[2 * k + 1] = 1.0  # Taxa de cooperação do agente
        obs[2 * k + 2] = 1.0  # Taxa de cooperação recente do oponente (últimas 5)
        obs[2 * k + 3] = 0.0  # Progresso da partida
    else:
        opp_coop = sum(1 for _, o in history if o == 0) / total_turns
        agent_coop = sum(1 for a, _ in history if a == 0) / total_turns
        last_5 = history[-5:]
        opp_recent_coop = sum(1 for _, o in last_5 if o == 0) / len(last_5)

        obs[2 * k] = opp_coop
        obs[2 * k + 1] = agent_coop
        obs[2 * k + 2] = opp_recent_coop
        obs[2 * k + 3] = min(total_turns / 200.0, 1.0)

    return obs


class IPDEnv(gym.Env):
    """Ambiente Gymnasium que encapsula partidas contra um pool do Axelrod."""

    metadata = {"render_modes": []}

    def __init__(self, opponent_pool: list[axl.Player], k: int = 15, w: float = 0.995):
        super().__init__()
        self.opponent_pool = opponent_pool
        self.k = k
        self.w = w

        obs_dim = 2 * k + 4
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )

        self.opp: axl.Player | None = None
        self.agent_proxy: axl.Player | None = None
        self.history: list[tuple[int, int]] = []

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        idx = int(self.np_random.integers(0, len(self.opponent_pool)))
        self.opp = self.opponent_pool[idx].clone()
        self.opp.set_seed(int(self.np_random.integers(0, 2**31 - 1)))

        self.agent_proxy = axl.Player()
        self.history = []
        return build_observation(self.history, self.k), {}

    def step(self, action: int):
        action = int(action)
        opp_axl = self.opp.strategy(self.agent_proxy)
        opp_action = 0 if opp_axl == axl.Action.C else 1
        agent_axl = axl.Action.C if action == 0 else axl.Action.D

        self.agent_proxy.update_history(agent_axl, opp_axl)
        self.opp.update_history(opp_axl, agent_axl)

        reward = float(PAYOFFS[(action, opp_action)])
        self.history.append((action, opp_action))

        terminated = bool(self.np_random.random() > self.w)
        truncated = False
        obs = build_observation(self.history, self.k)

        return obs, reward, terminated, truncated, {}


class DenseRLPlayer(axl.Player):
    """Encapsula a Feed-Forward Network (PPO) treinada como jogador do Axelrod."""

    name = "Dense FFN (PPO)"
    classifier = {
        "memory_depth": float("inf"),
        "stochastic": False,
        "long_run_time": False,
        "inspects_source": False,
        "manipulates_source": False,
        "manipulates_state": False,
    }

    def __init__(self, model: PPO, k: int = 15):
        super().__init__()
        self.model = model
        self.k = k

    def __repr__(self) -> str:
        return self.name

    def strategy(self, opponent: axl.Player) -> axl.Action:
        history = [
            (0 if a == axl.Action.C else 1, 0 if o == axl.Action.C else 1)
            for a, o in zip(self.history, opponent.history)
        ]
        obs = build_observation(history, self.k)
        action, _ = self.model.predict(obs, deterministic=True)
        return axl.Action.C if int(action) == 0 else axl.Action.D


def build_balanced_datasets(
    train_ratio: float = 0.6,
    max_per_stratum: int | None = 15,
    seed: int = 42,
) -> tuple[list[axl.Player], list[axl.Player]]:
    """Mesma divisão estratificada do experimento tabular para comparação justa."""
    rng = np.random.default_rng(seed)
    strata = defaultdict(list)

    for strat_cls in axl.strategies:
        clf = strat_cls.classifier
        if (
            clf.get("long_run_time", False)
            or clf.get("inspects_source", False)
            or clf.get("manipulates_source", False)
            or clf.get("manipulates_state", False)
        ):
            continue

        try:
            _ = strat_cls()
        except TypeError:
            continue

        probe_match = axl.Match((strat_cls(), axl.Cooperator()), turns=15, seed=seed)
        interactions = probe_match.play()
        is_nice = all(my_act == axl.Action.C for my_act, _ in interactions)
        is_stochastic = bool(clf.get("stochastic", False))

        stratum_key = (
            "Gentil" if is_nice else "Agressiva",
            "Estocástica" if is_stochastic else "Determinística",
        )
        strata[stratum_key].append(strat_cls)

    train_pool, test_pool = [], []
    for key, cls_list in sorted(strata.items()):
        indices = rng.permutation(len(cls_list))
        shuffled = [cls_list[i] for i in indices]
        if max_per_stratum is not None:
            shuffled = shuffled[:max_per_stratum]

        split_idx = int(len(shuffled) * train_ratio)
        train_pool.extend(c() for c in shuffled[:split_idx])
        test_pool.extend(c() for c in shuffled[split_idx:])

    return train_pool, test_pool


if __name__ == "__main__":
    K_WINDOW = 60
    SEED = 42

    train_opponents, test_opponents = build_balanced_datasets(
        train_ratio=0.6,
        max_per_stratum=15,
        seed=SEED,
    )

    # 1. Criação do ambiente e treinamento da Feed-Forward Network (MlpPolicy)
    env = IPDEnv(opponent_pool=train_opponents, k=K_WINDOW, w=0.995)

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        gamma=0.96,
        ent_coef=0.01,
        policy_kwargs={"net_arch": [64, 64]},  # Duas camadas densas de 64 neurônios
        seed=SEED,
        verbose=1,
    )

    print("Treinando Feed-Forward Network (PPO)...")
    model.learn(total_timesteps=300_000)

    # 2. Avaliação no torneio de teste (25 participantes) e completo (61 participantes)
    agent = DenseRLPlayer(model=model, k=K_WINDOW)

    test_tournament = axl.Tournament(
        [agent] + test_opponents, turns=200, repetitions=10, seed=SEED
    )
    test_results = test_tournament.play()
    rank_test = test_results.ranked_names.index(agent.name) + 1
    print(f"\nPosição no Torneio Inédito (Teste): {rank_test}º de {len(test_opponents) + 1}")
    print("Top 10 (Teste):", test_results.ranked_names[:10])

    full_players = [agent] + train_opponents + test_opponents
    full_tournament = axl.Tournament(
        full_players, turns=200, repetitions=10, seed=SEED
    )
    full_results = full_tournament.play()
    rank_full = full_results.ranked_names.index(agent.name) + 1
    print(f"\nPosição no Torneio Completo: {rank_full}º de {len(full_players)}")
    print("Top 10 (Geral):", full_results.ranked_names[:10])