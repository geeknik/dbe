import random
import unittest
from unittest.mock import patch

import numpy as np

import main


class TestQLearningUpdate(unittest.TestCase):

    def test_q_learning_update_matches_hand_derived_target(self):
        state = main.State('192.168.1.1', 0)
        next_state = main.State('192.168.1.1', 1)
        q_table = {
            state: {a: 0.0 for a in main.action_map},
            next_state: {a: float(a) * 10 for a in main.action_map},
        }

        main.q_learning_update(q_table, state, 0, 10.0, next_state, 0.2, 0.9)

        # target = 10 + 0.9 * max Q[next_state] = 10 + 0.9 * 40 = 46
        self.assertAlmostEqual(q_table[state][0], 0.2 * (46.0 - 0.0), places=12)
        self.assertEqual(q_table[state][1], 0.0)

    def test_q_learning_update_at_terminal_omits_bootstrap(self):
        state = main.State('192.168.1.1', 7)
        terminal = main.State('192.168.1.1', 8)
        q_table = {
            state: {a: 20.0 for a in main.action_map},
            terminal: {a: 999.0 for a in main.action_map},
        }

        main.q_learning_update(q_table, state, 2, 210.0, terminal, 0.5, 0.9, terminal=True)

        self.assertAlmostEqual(q_table[state][2], 0.5 * (210.0 - 20.0) + 20.0, places=12)
        self.assertEqual(q_table[terminal][0], 999.0)

    def test_q_learning_update_initializes_unseen_next_state(self):
        state = main.State('192.168.1.1', 0)
        next_state = main.State('192.168.1.1', 1)
        q_table = {state: {a: 0.0 for a in main.action_map}}

        main.q_learning_update(q_table, state, 0, 10.0, next_state, 0.5, 0.9)

        self.assertIn(next_state, q_table)
        self.assertEqual(q_table[next_state][0], main.SYMBOLIC_PRIOR)
        self.assertAlmostEqual(q_table[state][0], 0.5 * (10.0 + 0.9 * main.SYMBOLIC_PRIOR), places=12)

    def test_step_size_follows_robbins_monro_schedule(self):
        state = main.State('192.168.1.1', 0)
        with patch.object(main, 'Q_VISITS', {(state, 0): 0}):
            first = main.step_size(state, 0)
        with patch.object(main, 'Q_VISITS', {(state, 0): main.ALPHA_SCALE}):
            second = main.step_size(state, 0)
        with patch.object(main, 'Q_VISITS', {(state, 0): main.ALPHA_SCALE * 2}):
            third = main.step_size(state, 0)

        self.assertAlmostEqual(first, main.INITIAL_LEARNING_RATE, places=12)
        self.assertAlmostEqual(second, main.INITIAL_LEARNING_RATE / 2, places=12)
        self.assertAlmostEqual(third, main.INITIAL_LEARNING_RATE / 3, places=12)
        self.assertTrue(first > second > third)

    def test_epsilon_for_episode_decays_and_respects_floor(self):
        values = [main.epsilon_for_episode(i) for i in (0, 10, 100, 10000)]
        self.assertAlmostEqual(values[0], main.INITIAL_EXPLORATION_PROBABILITY, places=12)
        self.assertTrue(values[0] > values[1] > values[2] > values[3])
        self.assertGreaterEqual(values[3], main.EPSILON_MIN)
        self.assertAlmostEqual(values[3], main.EPSILON_MIN, places=12)


class TestPolicyPriority(unittest.TestCase):

    def setUp(self):
        memory_patch = patch('main.long_term_memory', main.LongTermMemory(capacity=100))
        memory_patch.start()
        self.addCleanup(memory_patch.stop)

    def test_greedy_q_overrides_symbolic_and_ltm(self):
        state = main.State('192.168.1.1', 0)
        main.long_term_memory.store((state, 1, 10, main.State('192.168.1.1', 0)))
        q_table = {state: {a: 0.0 for a in main.action_map}}
        q_table[state][4] = 100.0

        with patch('main.np.random.rand', return_value=0.99):
            self.assertEqual(main.choose_action(q_table, state, 0.1), 4)

    def test_tie_break_prefers_ltm_then_symbolic(self):
        state = main.State('192.168.1.1', 0)
        q_table = {state: {a: 0.0 for a in main.action_map}}

        with patch('main.np.random.rand', return_value=0.99):
            self.assertEqual(main.choose_action(q_table, state, 0.1), 0)  # symbolic

        main.long_term_memory.store((state, 3, 10, main.State('192.168.1.1', 0)))
        with patch('main.np.random.rand', return_value=0.99):
            self.assertEqual(main.choose_action(q_table, state, 0.1), 3)  # LTM

    def test_symbolic_prior_initializes_untrained_state(self):
        state = main.State('192.168.1.1', 0)
        q_values = main.initialize_state_q_values({}, state)

        self.assertEqual(q_values[0], main.SYMBOLIC_PRIOR)
        self.assertEqual([a for a, v in q_values.items() if v == main.SYMBOLIC_PRIOR], [0])
        self.assertLess(main.SYMBOLIC_PRIOR, main.GOAL_BONUS)

    def test_exploration_rate_matches_epsilon_with_fixed_seed(self):
        np.random.seed(7)
        random.seed(7)
        state = main.State('192.168.1.1', 0)
        q_table = {state: {a: 0.0 for a in main.action_map}}
        epsilon = 0.3
        trials = 10000

        with patch('main.random.choice', return_value=-1):
            explorations = sum(
                main.choose_action(q_table, state, epsilon) == -1 for _ in range(trials)
            )

        # Binomial sd = sqrt(0.3*0.7/10000) ~= 0.0046; tolerance is >4 sd.
        self.assertAlmostEqual(explorations / trials, epsilon, delta=0.02)


class TestSimulationRewardModel(unittest.TestCase):

    def test_success_probabilities_are_bounded_and_state_dependent(self):
        env = main.SimulationEnvironment(seed=42)
        for action in main.action_map:
            probabilities = [env.success_probability(action, s) for s in range(main.MAX_STATE + 1)]
            for p in probabilities:
                self.assertGreaterEqual(p, main.MIN_SUCCESS)
                self.assertLessEqual(p, main.MAX_SUCCESS)
            self.assertTrue(all(a >= b for a, b in zip(probabilities, probabilities[1:])))
        self.assertGreater(
            env.success_probability(1, 0), env.success_probability(4, 0)
        )

    def test_empirical_expected_reward_matches_analytic_value(self):
        env = main.SimulationEnvironment(seed=42)
        state = main.State('192.168.1.1', 0)
        trials = 20000
        with patch('main.MAX_STATE', 10000):
            total = sum(
                main.take_action(0, state.ip, state, environment=env)[0] for _ in range(trials)
            )

        p = env.success_probability(0, 0)
        expected = p * main.REWARD_SUCCESS + (1 - p) * main.REWARD_FAILURE
        # sd of mean = sqrt(15^2 * p(1-p) / 20000) ~= 0.05; tolerance ~4 sd.
        self.assertAlmostEqual(total / trials, expected, delta=0.3)


class TestConvergenceProof(unittest.TestCase):

    def test_q_learning_converges_to_hand_derived_optimal_values(self):
        # Two-state MDP: action 0 gives +10 and terminates; action 1 gives -5 and stays.
        # Analytic Q*: Q(0) = 10, Q(1) = -5 + 0.9 * 10 = 4.
        q_table = {0: {0: 0.0, 1: 0.0}}
        gamma = 0.9
        rng = random.Random(42)

        for step in range(5000):
            epsilon = max(0.05, 1.0 / (1.0 + step / 100.0))
            action = rng.randrange(2) if rng.random() < epsilon else max(q_table[0], key=q_table[0].get)
            reward, terminal = (10.0, True) if action == 0 else (-5.0, False)
            alpha = 0.5 / (1.0 + step / 100.0)  # Robbins-Monro step size for the proof MDP
            main.q_learning_update(q_table, 0, action, reward, 0, alpha, gamma=gamma, terminal=terminal)

        q_values = q_table[0]
        self.assertAlmostEqual(q_values[0], 10.0, delta=1e-3)
        self.assertAlmostEqual(q_values[1], 4.0, delta=1e-3)
        self.assertEqual(max(q_values, key=q_values.get), 0)

    def test_train_single_ip_converges_to_value_iteration_oracle(self):
        # Independent oracle: value iteration on the documented simulation MDP
        # with MAX_STATE = 2 (states 0, 1; reaching state >= 2 is terminal).
        max_state = 2
        with patch.object(main, 'MAX_STATE', max_state), \
                patch.object(main, 'Q_VISITS', {}), \
                patch.object(main, 'SIM_ENV', main.SimulationEnvironment(seed=42)), \
                patch.object(main, 'long_term_memory', main.LongTermMemory(capacity=1000)), \
                patch('main.check_self_awareness', return_value=True):
            random.seed(42)
            main.np.random.seed(42)
            env = main.SIM_ENV

            def transition(state_number, action):
                return main.update_state(main.State('x', state_number), action).state_number

            def immediate_expectation(state_number, action, next_value):
                p = env.success_probability(action, state_number)
                nxt = transition(state_number, action)
                success = main.REWARD_SUCCESS + (main.GOAL_BONUS if nxt >= max_state else 0.0)
                return p * success + (1 - p) * main.REWARD_FAILURE + (
                    0.0 if nxt >= max_state else main.DISCOUNT_FACTOR * next_value[nxt]
                )

            values = {s: 0.0 for s in range(max_state)}
            for _ in range(10000):
                updated = {
                    s: max(immediate_expectation(s, a, values) for a in main.action_map)
                    for s in range(max_state)
                }
                if max(abs(updated[s] - values[s]) for s in values) < 1e-10:
                    values = updated
                    break
                values = updated

            q_star = {
                s: [immediate_expectation(s, a, values) for a in main.action_map]
                for s in range(max_state)
            }
            oracle_policy = [
                max(main.action_map, key=lambda a, s=s: q_star[s][a])
                for s in range(max_state)
            ]

            q_table = {}
            for _ in range(2000):
                q_table = main.train_single_ip(q_table, '192.0.2.1', 0.2)

            learned_policy = [
                max(main.action_map, key=lambda a, s=s: q_table[main.State('192.0.2.1', s)][a])
                for s in range(max_state)
            ]
            max_error = max(
                abs(q_table[main.State('192.0.2.1', s)][a] - q_star[s][a])
                for s in range(max_state) for a in main.action_map
            )

        self.assertEqual(learned_policy, oracle_policy)
        self.assertLess(max_error, 30.0)
        self.assertGreater(q_table[main.State('192.0.2.1', 1)][0], 150.0)


if __name__ == '__main__':
    unittest.main()
