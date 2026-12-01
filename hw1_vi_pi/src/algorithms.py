import numpy as np

GAMMA = 0.9
GRID_SIZE_GW = 4
TERMINAL_STATES_GW = {(0, 2): 10, (2, 2): -10}
STEP_REWARD_GW = -1
ACTIONS_GW = {
    "U": (-1, 0),
    "D": (1, 0),
    "L": (0, -1),
    "R": (0, 1),
}


def value_iteration(gamma: float = GAMMA, theta: float = 1e-4, verbose: bool = False) -> np.ndarray:
    """Выполняет алгоритм итерации по ценности (Value Iteration) для Grid World."""
    V = np.zeros((GRID_SIZE_GW, GRID_SIZE_GW))
    iteration = 0

    while True:
        V_new = np.copy(V)
        delta = 0.0

        if verbose:
            print(f"--- VI Итерация: {iteration} ---")
            print(np.round(V, 2))

        for r in range(GRID_SIZE_GW):
            for c in range(GRID_SIZE_GW):
                if (r, c) in TERMINAL_STATES_GW:
                    V_new[r, c] = 0.0
                    continue

                action_values = []
                for _, (dr, dc) in ACTIONS_GW.items():
                    next_r = max(0, min(GRID_SIZE_GW - 1, r + dr))
                    next_c = max(0, min(GRID_SIZE_GW - 1, c + dc))

                    reward = TERMINAL_STATES_GW.get((next_r, next_c), STEP_REWARD_GW)
                    val = reward + gamma * V[next_r, next_c]
                    action_values.append(val)

                best_value = max(action_values)
                delta = max(delta, float(np.abs(best_value - V[r, c])))
                V_new[r, c] = best_value

        V = V_new
        iteration += 1

        if delta < theta:
            if verbose:
                print(f"\nСходимость достигнута на итерации {iteration}!")
            break

    return V


def extract_policy(V: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    """Извлекает оптимальную политику из оптимальной функции ценности V* для Grid World."""
    policy = np.full((GRID_SIZE_GW, GRID_SIZE_GW), "", dtype=object)

    for r in range(GRID_SIZE_GW):
        for c in range(GRID_SIZE_GW):
            if (r, c) in TERMINAL_STATES_GW:
                continue

            best_action = None
            best_value = -float("inf")

            for action, (dr, dc) in ACTIONS_GW.items():
                next_r = max(0, min(GRID_SIZE_GW - 1, r + dr))
                next_c = max(0, min(GRID_SIZE_GW - 1, c + dc))

                reward = TERMINAL_STATES_GW.get((next_r, next_c), STEP_REWARD_GW)
                val = reward + gamma * V[next_r, next_c]

                if val > best_value:
                    best_value = val
                    best_action = action

            policy[r, c] = best_action

    return policy


def compute_value_function(policy_indices: np.ndarray, env, gamma: float, theta_eval: float) -> np.ndarray:
    """Оценивает заданную политику (Policy Evaluation) для среды Gymnasium."""
    V = np.zeros(env.observation_space.n)

    while True:
        V_old = np.copy(V)
        delta = 0.0

        for state in range(env.observation_space.n):
            action = int(policy_indices[state])
            new_v_s = 0.0
            for prob, next_state, reward, done in env.unwrapped.P[state][action]:
                new_v_s += prob * (reward + gamma * V_old[next_state] * (not done))
            V[state] = new_v_s
            delta = max(delta, float(np.abs(V_old[state] - V[state])))

        if delta < theta_eval:
            break

    return V


def extract_policy_from_v(value_table: np.ndarray, env, gamma: float) -> np.ndarray:
    """Извлекает детерминированную политику на основе функции ценности V (Policy Improvement)."""
    policy_indices = np.zeros(env.observation_space.n, dtype=int)

    for state in range(env.observation_space.n):
        Q_table = np.zeros(env.action_space.n)
        for action in range(env.action_space.n):
            for prob, next_state, reward, done in env.unwrapped.P[state][action]:
                Q_table[action] += prob * (reward + gamma * value_table[next_state] * (not done))
        policy_indices[state] = int(np.argmax(Q_table))

    return policy_indices


def policy_iteration(env, gamma: float = GAMMA, theta_eval: float = 1e-10, verbose: bool = False):
    """Основной цикл алгоритма Policy Iteration."""
    rng = np.random.default_rng(42)
    old_policy_indices = rng.integers(0, env.action_space.n, env.observation_space.n)
    no_of_iterations = 200
    V = np.zeros(env.observation_space.n)

    for i in range(no_of_iterations):
        V = compute_value_function(old_policy_indices, env, gamma, theta_eval)
        new_policy_indices = extract_policy_from_v(V, env, gamma)

        if verbose:
            grid_size = int(np.sqrt(env.observation_space.n))
            print(f"--- PI Итерация {i + 1} ---")
            print(np.round(V.reshape(grid_size, grid_size), 3))
            print(new_policy_indices.reshape(grid_size, grid_size))

        if np.array_equal(old_policy_indices, new_policy_indices):
            if verbose:
                print(f"\nАлгоритм сошелся за {i + 1} итераций!")
            break

        old_policy_indices = np.copy(new_policy_indices)

    return new_policy_indices, V
