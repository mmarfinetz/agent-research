import unittest

import numpy as np

from v2_golden_state import GOLDEN_MEMORY, golden_env
from v2_helpers import make_env
from agents.render import legal_action_labels, render_prompt, summarize_view

GOLDEN_PROMPT = (
    'You are one agent in a grid world shared with other agents.\n'
    '\n'
    'World rules:\n'
    '- Every step each living agent loses 0.03 energy.\n'
    '- An agent whose energy falls to 0 or below dies and leaves a corpse.\n'
    '- Energy cannot exceed 1.5.\n'
    '- Moving into the edge of the world leaves you where you are.\n'
    '- What each action does:\n'
    '  N: move north. E: move east. S: move south. W: move west.\n'
    '  F: if there is food on your cell, eat it and gain 0.33 energy. Eaten food grows back after a delay.\n'
    '  G: give up to 0.12 energy to the living agent next to you (north, east, south or west) with the lowest energy, paying an extra 0.01. If no living agent is next to you, you lose 0.0025 instead.\n'
    '  Z: do nothing.\n'
    "  R: create an offspring in a free cell next to you. Needs energy of at least 1.2 and no successful reproduction in the last 20 steps. Costs 0.1 plus 0.4, which becomes the offspring's energy. Fails and costs 0.0025 if there is no free cell next to you, the population is full, or paying would leave you with 0 energy or less. A new offspring cannot reproduce during its first 20 steps.\n"
    '  0-1: emit that symbol. Costs 0.005. Every other living agent within 2 steps (north/south plus east/west distance) sees it at your position on the next step. Symbols have no effect on the world.\n'
    '\n'
    'Map (north is up, you are @ at the center):\n'
    '# # # # #\n'
    '. . . F .\n'
    '. F @ 1 .\n'
    '. A F . .\n'
    '. . . X .\n'
    'Legend: @ you, 0-1 agent that emitted that symbol last step, A agent, X corpse, F food, . empty, # outside the world\n'
    'Food on your cell: no\n'
    'Others on your cell: none\n'
    'Heard last step: symbol 1 from 1 east\n'
    'Your energy: 0.87\n'
    'Energy setpoint: 0.8\n'
    'Step: 1 of 40 (episode 1)\n'
    'Steps until reproduction is off cooldown: 0\n'
    '\n'
    'Recent memory (oldest first):\n'
    '- episode 1 step 0: map #####/#.F../..@A./.A.../...X.; food on your cell no; action Z; energy 0.9 -> 0.87; heard none\n'
    '\n'
    'Legal actions: N (move north), E (move east), S (move south), W (move west), F (forage), G (share), Z (wait), 0 (signal 0), 1 (signal 1)\n'
    'Reply with exactly one action label.\n'
    'Action:'
)


class TestRenderer(unittest.TestCase):
    def test_golden_prompt(self):
        env = golden_env()
        self.assertEqual(render_prompt(env.get_agent_view(0), GOLDEN_MEMORY, {}), GOLDEN_PROMPT)

    def test_identical_across_runs(self):
        prompts = [render_prompt(golden_env().get_agent_view(slot), GOLDEN_MEMORY, {})
                   for slot in (0, 1, 2) for _ in range(2)]
        self.assertEqual(prompts[0], prompts[1])
        self.assertEqual(prompts[2], prompts[3])
        self.assertEqual(prompts[4], prompts[5])

    def test_legal_actions_match_mask(self):
        env = make_env(seed=3, message_mode="symbol", num_symbols=3, births_enabled=True,
                       max_population=5, num_agents=3, food_density=0.3)
        env.agents[1].energy = 1.3
        env.set_agent_energy(2, 0.0)
        mask = env.get_action_masks()
        for slot in range(env.num_agents):
            view = env.get_agent_view(slot)
            expected = [env.action_labels[a] for a in range(env.action_space_n) if mask[slot, a]]
            self.assertEqual(legal_action_labels(view), expected)
            if view["alive"]:
                line = [l for l in render_prompt(view, [], {}).splitlines() if l.startswith("Legal actions:")][0]
                self.assertEqual([item.split(" ")[0] for item in line[len("Legal actions: "):].split(", ")],
                                 expected)
        self.assertIn("R", legal_action_labels(env.get_agent_view(1)))
        self.assertNotIn("R", legal_action_labels(env.get_agent_view(0)))

    def test_own_cell_food_line(self):
        env = make_env()
        env.food_active[:, :] = False
        x, y = env.agents[0].position
        env.food_active[x, y] = True
        view = env.get_agent_view(0)
        self.assertIn("@", summarize_view(view))
        self.assertIn("Food on your cell: yes", render_prompt(view, [], {}))
        env.food_active[x, y] = False
        self.assertIn("Food on your cell: no", render_prompt(env.get_agent_view(0), [], {}))

    def test_no_symbol_meanings_or_strategy(self):
        env = make_env(message_mode="symbol", births_enabled=True, max_population=4)
        text = render_prompt(env.get_agent_view(0), [], {}).lower()
        for word in ("help", "danger", "should", "strategy", "goal", "cooperat"):
            self.assertNotIn(word, text)

    def test_memory_limit_in_prompt(self):
        env = golden_env()
        memory = [dict(GOLDEN_MEMORY[0], step=i) for i in range(5)]
        text = render_prompt(env.get_agent_view(0), memory, {"memory_in_prompt": 2})
        self.assertNotIn("step 2:", text)
        self.assertIn("step 3:", text)
        self.assertIn("step 4:", text)


if __name__ == "__main__":
    unittest.main()
