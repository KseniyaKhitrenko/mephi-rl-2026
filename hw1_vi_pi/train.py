import argparse

import gymnasium as gym

from src.algorithms import extract_policy, policy_iteration, value_iteration


def main():
    parser = argparse.ArgumentParser(description="Запуск алгоритмов RL")
    parser.add_argument("--algo", choices=["vi", "pi"], default="vi", help="Алгоритм: vi или pi")
    parser.add_argument("--gamma", type=float, default=0.9, help="Коэффициент дисконтирования")
    args = parser.parse_args()

    if args.algo == "vi":
        print(f"Запуск Value Iteration на Grid World (gamma={args.gamma})...")
        V = value_iteration(gamma=args.gamma, verbose=False)
        policy = extract_policy(V, gamma=args.gamma)
        print("Оптимальная политика:\n", policy)
    else:
        print(f"Запуск Policy Iteration на Frozen Lake (gamma={args.gamma})...")
        env = gym.make("FrozenLake-v1", is_slippery=False)
        policy, V = policy_iteration(env, gamma=args.gamma, verbose=False)
        print("Оптимальная политика (индексы):\n", policy.reshape(4, 4))
        env.close()


if __name__ == "__main__":
    main()
