import csv
import itertools
import time
from collections import defaultdict
from pathlib import Path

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
    """Vetor contínuo: últimas k jogadas alinhadas (2*k) + 4 estatísticas globais."""
    obs = np.zeros(2 * k + 4, dtype=np.float32)

    recent = history[-k:]
    for i, (agent_act, opp_act) in enumerate(reversed(recent)):
        obs[2 * i] = 1.0 if agent_act == 0 else -1.0
        obs[2 * i + 1] = 1.0 if opp_act == 0 else -1.0

    total_turns = len(history)
    if total_turns == 0:
        obs[2 * k] = 1.0
        obs[2 * k + 1] = 1.0
        obs[2 * k + 2] = 1.0
        obs[2 * k + 3] = 0.0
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
    """Ambiente Gymnasium para o Dilema do Prisioneiro Iterado."""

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
        obs = build_observation(self.history, self.k)
        return obs, reward, terminated, False, {}


class DenseRLPlayer(axl.Player):
    """Jogador Axelrod encapsulando a Feed-Forward Network treinada com PPO."""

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
    """Separa estratégias justas do Axelrod em estratos comportamentais."""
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


def extract_agent_metrics(
    results: axl.ResultSet,
    agent_name: str,
    n_players: int,
    repetitions: int,
) -> dict:
    """Extrai ranking, pontuação e contagem de vitórias do agente no torneio."""
    rank = results.ranked_names.index(agent_name) + 1
    agent_idx = results.players.index(agent_name)

    norm_scores_arr = np.array(results.normalised_scores)
    agent_norm_scores = (
        norm_scores_arr[agent_idx]
        if norm_scores_arr.shape[0] == n_players
        else norm_scores_arr[:, agent_idx]
    )

    tot_scores_arr = np.array(results.scores)
    agent_tot_scores = (
        tot_scores_arr[agent_idx]
        if tot_scores_arr.shape[0] == n_players
        else tot_scores_arr[:, agent_idx]
    )

    wins_arr = np.array(results.wins)
    agent_wins = (
        wins_arr[agent_idx]
        if wins_arr.shape[0] == n_players
        else wins_arr[:, agent_idx]
    )

    matches_per_rep = n_players - 1
    total_matches = matches_per_rep * repetitions
    total_wins = int(np.sum(agent_wins))
    mean_wins_per_rep = float(np.mean(agent_wins))
    win_rate_pct = (total_wins / total_matches) * 100.0 if total_matches > 0 else 0.0

    return {
        "rank": rank,
        "total_jogadores": n_players,
        "pontos_medios_turno": round(float(np.mean(agent_norm_scores)), 4),
        "pontos_totais_medios_rep": round(float(np.mean(agent_tot_scores)), 2),
        "vitorias_medias_rep": round(mean_wins_per_rep, 2),
        "vitorias_totais": total_wins,
        "partidas_disputadas": total_matches,
        "taxa_vitoria_pct": round(win_rate_pct, 2),
    }


def load_completed_runs(raw_csv_path: Path) -> set[tuple[int, int, int, int]]:
    """Lê execuções já salvas para permitir retomada caso o script seja interrompido."""
    completed = set()
    if not raw_csv_path.exists():
        return completed

    with raw_csv_path.open(mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            completed.add(
                (
                    int(row["k"]),
                    int(row["num_camadas"]),
                    int(row["largura_camada"]),
                    int(row["execucao"]),
                )
            )
    return completed


def update_summary_csv(raw_csv_path: Path, summary_csv_path: Path) -> None:
    """Agrega as execuções por configuração calculando média e desvio padrão."""
    if not raw_csv_path.exists():
        return

    grouped: dict[tuple[int, int, int], list[dict]] = defaultdict(list)
    with raw_csv_path.open(mode="r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (
                int(row["k"]),
                int(row["num_camadas"]),
                int(row["largura_camada"]),
            )
            grouped[key].append(row)

    summary_fields = [
        "k",
        "num_camadas",
        "largura_camada",
        "arquitetura",
        "num_execucoes",
        "tempo_treino_medio_seg",
        "teste_rank_media",
        "teste_rank_dp",
        "teste_pontos_turno_media",
        "teste_pontos_turno_dp",
        "teste_vitorias_totais_media",
        "teste_taxa_vitoria_media_pct",
        "teste_taxa_vitoria_dp_pct",
        "geral_rank_media",
        "geral_rank_dp",
        "geral_pontos_turno_media",
        "geral_pontos_turno_dp",
        "geral_vitorias_totais_media",
        "geral_taxa_vitoria_media_pct",
        "geral_taxa_vitoria_dp_pct",
    ]

    def stats(rows: list[dict], col: str, decimals: int = 2) -> tuple[float, float]:
        vals = np.array([float(r[col]) for r in rows], dtype=np.float64)
        mean_val = round(float(np.mean(vals)), decimals)
        std_val = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, decimals)
        return mean_val, std_val

    summary_rows = []
    for (k_val, depth, width), rows in grouped.items():
        t_mean, _ = stats(rows, "tempo_treino_seg", 2)
        tr_mean, tr_std = stats(rows, "teste_rank", 2)
        tp_mean, tp_std = stats(rows, "teste_pontos_medios_turno", 4)
        tv_mean, _ = stats(rows, "teste_vitorias_totais", 2)
        tw_mean, tw_std = stats(rows, "teste_taxa_vitoria_pct", 2)

        gr_mean, gr_std = stats(rows, "geral_rank", 2)
        gp_mean, gp_std = stats(rows, "geral_pontos_medios_turno", 4)
        gv_mean, _ = stats(rows, "geral_vitorias_totais", 2)
        gw_mean, gw_std = stats(rows, "geral_taxa_vitoria_pct", 2)

        summary_rows.append(
            {
                "k": k_val,
                "num_camadas": depth,
                "largura_camada": width,
                "arquitetura": str([width] * depth),
                "num_execucoes": len(rows),
                "tempo_treino_medio_seg": t_mean,
                "teste_rank_media": tr_mean,
                "teste_rank_dp": tr_std,
                "teste_pontos_turno_media": tp_mean,
                "teste_pontos_turno_dp": tp_std,
                "teste_vitorias_totais_media": tv_mean,
                "teste_taxa_vitoria_media_pct": tw_mean,
                "teste_taxa_vitoria_dp_pct": tw_std,
                "geral_rank_media": gr_mean,
                "geral_rank_dp": gr_std,
                "geral_pontos_turno_media": gp_mean,
                "geral_pontos_turno_dp": gp_std,
                "geral_vitorias_totais_media": gv_mean,
                "geral_taxa_vitoria_media_pct": gw_mean,
                "geral_taxa_vitoria_dp_pct": gw_std,
            }
        )

    # Ordena o resumo pela melhor colocação média no torneio inédito de teste
    summary_rows.sort(key=lambda r: (r["teste_rank_media"], -r["teste_pontos_turno_media"]))

    with summary_csv_path.open(mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)


if __name__ == "__main__":
    DATASET_SEED = 42
    RUN_SEEDS = [101, 202, 303]  # 3 execuções independentes por configuração
    TOTAL_TIMESTEPS = 300_000
    REPETITIONS = 5

    # Grade completa (Produto Cartesiano): 5 x 3 x 3 = 45 configurações (135 execuções)
    K_VALUES = [6, 12, 25, 50, 100]
    DEPTHS = [1, 2, 3]          # Quantidade de camadas ocultas
    WIDTHS = [32, 64, 128]      # Tamanho de cada camada oculta

    RAW_CSV_PATH = Path("resultados_dense_rl_bruto.csv")
    SUMMARY_CSV_PATH = Path("resultados_dense_rl_resumo.csv")

    train_opponents, test_opponents = build_balanced_datasets(
        train_ratio=0.6,
        max_per_stratum=15,
        seed=DATASET_SEED,
    )

    raw_fieldnames = [
        "config_id",
        "k",
        "num_camadas",
        "largura_camada",
        "arquitetura",
        "execucao",
        "run_seed",
        "tempo_treino_seg",
        "teste_rank",
        "teste_total_jogadores",
        "teste_pontos_medios_turno",
        "teste_pontos_totais_medios_rep",
        "teste_vitorias_medias_rep",
        "teste_vitorias_totais",
        "teste_partidas_disputadas",
        "teste_taxa_vitoria_pct",
        "geral_rank",
        "geral_total_jogadores",
        "geral_pontos_medios_turno",
        "geral_pontos_totais_medios_rep",
        "geral_vitorias_medias_rep",
        "geral_vitorias_totais",
        "geral_partidas_disputadas",
        "geral_taxa_vitoria_pct",
    ]

    completed_runs = load_completed_runs(RAW_CSV_PATH)
    if not RAW_CSV_PATH.exists():
        with RAW_CSV_PATH.open(mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=raw_fieldnames)
            writer.writeheader()

    all_configs = list(itertools.product(K_VALUES, DEPTHS, WIDTHS))
    total_runs = len(all_configs) * len(RUN_SEEDS)
    current_run_counter = 0

    print(
        f"Iniciando Grid Search completo: {len(all_configs)} configurações x "
        f"{len(RUN_SEEDS)} execuções = {total_runs} treinos."
    )
    if completed_runs:
        print(f"Retomando execução: {len(completed_runs)} treinos já concluídos serão pulados.")

    for config_id, (k_val, depth, width) in enumerate(all_configs, start=1):
        arch = [width] * depth

        for exec_num, run_seed in enumerate(RUN_SEEDS, start=1):
            current_run_counter += 1
            run_key = (k_val, depth, width, exec_num)

            if run_key in completed_runs:
                continue

            print(
                f"\n[{current_run_counter}/{total_runs}] Config {config_id}/{len(all_configs)} | "
                f"K={k_val}, Arquitetura={arch} | Execução {exec_num}/{len(RUN_SEEDS)} (seed={run_seed})"
            )

            env = IPDEnv(opponent_pool=train_opponents, k=k_val, w=0.995)

            model = PPO(
                policy="MlpPolicy",
                env=env,
                learning_rate=3e-4,
                n_steps=2048,
                batch_size=64,
                gamma=0.96,
                ent_coef=0.01,
                policy_kwargs={"net_arch": arch},
                device="cpu",
                seed=run_seed,
                verbose=0,
            )

            t0 = time.perf_counter()
            model.learn(total_timesteps=TOTAL_TIMESTEPS)
            train_time = round(time.perf_counter() - t0, 2)

            agent = DenseRLPlayer(model=model, k=k_val)

            # Avaliação 1: Torneio inédito (Teste)
            test_players = [agent] + test_opponents
            test_tournament = axl.Tournament(
                test_players, turns=200, repetitions=REPETITIONS, seed=DATASET_SEED
            )
            test_results = test_tournament.play(progress_bar=False)
            m_test = extract_agent_metrics(
                test_results, agent.name, len(test_players), REPETITIONS
            )

            # Avaliação 2: Torneio completo (Treino + Teste)
            full_players = [agent] + train_opponents + test_opponents
            full_tournament = axl.Tournament(
                full_players, turns=200, repetitions=REPETITIONS, seed=DATASET_SEED
            )
            full_results = full_tournament.play(progress_bar=False)
            m_full = extract_agent_metrics(
                full_results, agent.name, len(full_players), REPETITIONS
            )

            row = {
                "config_id": config_id,
                "k": k_val,
                "num_camadas": depth,
                "largura_camada": width,
                "arquitetura": str(arch),
                "execucao": exec_num,
                "run_seed": run_seed,
                "tempo_treino_seg": train_time,
                "teste_rank": m_test["rank"],
                "teste_total_jogadores": m_test["total_jogadores"],
                "teste_pontos_medios_turno": m_test["pontos_medios_turno"],
                "teste_pontos_totais_medios_rep": m_test["pontos_totais_medios_rep"],
                "teste_vitorias_medias_rep": m_test["vitorias_medias_rep"],
                "teste_vitorias_totais": m_test["vitorias_totais"],
                "teste_partidas_disputadas": m_test["partidas_disputadas"],
                "teste_taxa_vitoria_pct": m_test["taxa_vitoria_pct"],
                "geral_rank": m_full["rank"],
                "geral_total_jogadores": m_full["total_jogadores"],
                "geral_pontos_medios_turno": m_full["pontos_medios_turno"],
                "geral_pontos_totais_medios_rep": m_full["pontos_totais_medios_rep"],
                "geral_vitorias_medias_rep": m_full["vitorias_medias_rep"],
                "geral_vitorias_totais": m_full["vitorias_totais"],
                "geral_partidas_disputadas": m_full["partidas_disputadas"],
                "geral_taxa_vitoria_pct": m_full["taxa_vitoria_pct"],
            }

            with RAW_CSV_PATH.open(mode="a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=raw_fieldnames)
                writer.writerow(row)

            update_summary_csv(RAW_CSV_PATH, SUMMARY_CSV_PATH)

            print(
                f"   -> {train_time}s | "
                f"Teste: {m_test['rank']}º/{m_test['total_jogadores']} "
                f"(Pts/turno={m_test['pontos_medios_turno']}, "
                f"Vitórias={m_test['vitorias_totais']}/{m_test['partidas_disputadas']}) | "
                f"Geral: {m_full['rank']}º/{m_full['total_jogadores']} "
                f"(Vitórias={m_full['vitorias_totais']}/{m_full['partidas_disputadas']})"
            )

    print(f"\nConcluído! Dados brutos em '{RAW_CSV_PATH}' e resumo estatístico em '{SUMMARY_CSV_PATH}'.")