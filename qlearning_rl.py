import axelrod as axl
import numpy as np
from collections import defaultdict

# Matriz clássica de Axelrod: (ação_agente, ação_oponente) -> pontos do agente
# 0 = Cooperar (C), 1 = Trair (D)
PAYOFFS = {
    (0, 0): 3,  # R: Recompensa por cooperação mútua
    (1, 0): 5,  # T: Tentação de trair
    (0, 1): 0,  # S: Cooperador explorado
    (1, 1): 1,  # P: Punição por traição mútua
}


def encode_state(history: list[tuple[int, int]], k: int) -> int:
    """Converte as últimas até k jogadas em um índice inteiro único."""
    recent = history[-k:]
    length = len(recent)
    # Deslocamento para separar históricos de tamanhos 0, 1, ..., k-1
    offset = sum(4**i for i in range(length))
    
    code = 0
    for agent_act, opp_act in recent:
        pair_val = 2 * agent_act + opp_act  # Mapeia (0,0)->0, (0,1)->1, (1,0)->2, (1,1)->3
        code = code * 4 + pair_val
    return offset + code


def train_q_learning(
    training_pool: list[axl.Player],
    k: int = 2,
    episodes: int = 25_000,
    alpha: float = 0.1,
    gamma: float = 0.96,
    w: float = 0.995,
) -> np.ndarray:
    """Treina uma tabela Q contra um pool heterogêneo de estratégias."""
    n_states = sum(4**i for i in range(k + 1))
    q_table = defaultdict(lambda: np.zeros(2, dtype=np.float64))

    epsilon = 1.0
    epsilon_min = 0.02
    epsilon_decay = (epsilon - epsilon_min) / (episodes * 0.8)

    for _ in range(episodes):
        # Sorteia um oponente do pool e reinicia seu estado interno
        opp = np.random.choice(training_pool).clone()
        opp.set_seed(int(np.random.randint(0, 2**31 - 1)))
        agent_proxy = axl.Player()  # Registra o histórico no formato esperado pelo axelrod
        history = []
        state = encode_state(history, k)

        while True:
            # Política epsilon-greedy
            q_values = q_table.get(state, np.zeros(2))
            action = int(np.argmax(q_values))
            
            # Oponente escolhe sua jogada olhando o histórico até o turno anterior
            opp_axl = opp.strategy(agent_proxy)
            opp_action = 0 if opp_axl == axl.Action.C else 1
            agent_axl = axl.Action.C if action == 0 else axl.Action.D

            # Sincroniza os históricos na biblioteca axelrod
            agent_proxy.update_history(agent_axl, opp_axl)
            opp.update_history(opp_axl, agent_axl)

            reward = PAYOFFS[(action, opp_action)]
            history.append((action, opp_action))
            next_state = encode_state(history, k)

            # Término estocástico (média de 1 / (1 - w) = 200 rodadas para w=0.995)
            done = np.random.rand() > w

            # Atualização de Bellman
            best_next_q = 0.0 if done else np.max(q_table[next_state])
            td_target = reward + gamma * best_next_q
            q_table[state, action] += alpha * (td_target - q_table[state, action])

            state = next_state
            if done:
                break

        epsilon = max(epsilon_min, epsilon - epsilon_decay)

    return q_table


class TabularQLearningPlayer(axl.Player):
    """Encapsula a tabela Q treinada como um jogador oficial do axelrod."""

    def __repr__(self) -> str:
        return self.name

    def __init__(self, q_table: np.ndarray, k: int = 2):
        super().__init__()
        self.q_table = q_table
        self.k = k
        self.classifier = self.classifier.copy()
        self.classifier["memory_depth"] = self.k

    name = "Tabular Q-Learner"
    classifier = {
        "memory_depth": 2,
        "stochastic": False,
        "long_run_time": False,
        "inspects_source": False,
        "manipulates_source": False,
        "manipulates_state": False,
    }

    def strategy(self, opponent: axl.Player) -> axl.Action:
        history = [
            (0 if a == axl.Action.C else 1, 0 if o == axl.Action.C else 1)
            for a, o in zip(self.history, opponent.history)
        ]
        state = encode_state(history, self.k)
        action = int(np.argmax(self.q_table[state]))
        return axl.Action.C if action == 0 else axl.Action.D


def build_balanced_datasets(
    train_ratio: float = 0.6,
    max_per_stratum: int | None = 15,
    seed: int = 42,
) -> tuple[list[axl.Player], list[axl.Player]]:
    """
    Filtra estratégias justas e rápidas do axelrod e faz uma divisão
    estratificada entre treino e teste por perfil comportamental.
    """
    rng = np.random.default_rng(seed)

    strata = defaultdict(list)

    for strat_cls in axl.strategies:
        clf = strat_cls.classifier
        # 1. Filtra estratégias lentas ou que manipulam/inspecionam o oponente
        if (
            clf.get("long_run_time", False)
            or clf.get("inspects_source", False)
            or clf.get("manipulates_source", False)
            or clf.get("manipulates_state", False)
        ):
            continue

        try:
            player = strat_cls()
        except TypeError:
            # Ignora eventuais estratégias que exijam parâmetros obrigatórios sem default
            continue

        # 2. Verifica se a estratégia é Gentil (nunca trai primeiro contra Cooperator)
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

    print("=== Distribuição dos Conjuntos (Treino vs. Teste) ===")
    for key, cls_list in sorted(strata.items()):
        # Embaralha a lista do estrato
        indices = rng.permutation(len(cls_list))
        shuffled = [cls_list[i] for i in indices]

        # Opcional: limita o tamanho máximo de cada estrato para evitar desbalanceamento
        if max_per_stratum is not None:
            shuffled = shuffled[:max_per_stratum]

        split_idx = int(len(shuffled) * train_ratio)
        train_cls = shuffled[:split_idx]
        test_cls = shuffled[split_idx:]

        train_pool.extend(c() for c in train_cls)
        test_pool.extend(c() for c in test_cls)

        print(
            f"{key[0]:9s} | {key[1]:14s} -> "
            f"Treino: {len(train_cls):2d} | Teste: {len(test_cls):2d}"
        )

    print(f"Total -> Treino: {len(train_pool)} | Teste: {len(test_pool)}\n")
    return train_pool, test_pool


if __name__ == "__main__":
    # Tamanho da memória do Q_learner
    k = 10

    train_opponents, test_opponents = build_balanced_datasets(
        train_ratio=0.6,
        max_per_stratum=15,
        seed=42,
    )

    # Escala episódios proporcionalmente ao tamanho do pool de treino
    total_episodes = len(train_opponents) * 2_500
    q_table = train_q_learning(train_opponents, k=k, episodes=total_episodes)

    agent = TabularQLearningPlayer(q_table, k=k)

    # 1. Avaliação rigorosa apenas contra estratégias inéditas (Teste)
    test_tournament = axl.Tournament([agent] + test_opponents, turns=200, repetitions=10)
    test_results = test_tournament.play()
    agent_rank_test = test_results.ranked_names.index(agent.name) + 1
    print(f"Posição no Torneio Inédito (Teste): {agent_rank_test}º de {len(test_opponents) + 1}")
    print("Top 10 (Teste):", test_results.ranked_names[:10])

    # 2. Avaliação no torneio completo (Treino + Teste)
    full_players = [agent] + train_opponents + test_opponents
    full_tournament = axl.Tournament(full_players, turns=200, repetitions=10)
    full_results = full_tournament.play()
    agent_rank_full = full_results.ranked_names.index(agent.name) + 1
    print(f"\nPosição no Torneio Completo: {agent_rank_full}º de {len(full_players)}")
    print("Top 10 (Geral):", full_results.ranked_names[:10])