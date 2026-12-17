import unittest

from react_agent_loop import Agent, Registry, Stop, Tool, ToolError, parse_action


def registry() -> Registry:
    return Registry([
        Tool("echo", ["text"], "repeat the text back", lambda text: text),
        Tool("boom", ["text"], "always fails", lambda text: (_ for _ in ()).throw(ToolError("boom"))),
    ])


class ScriptedModel:
    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.calls: list[list[dict]] = []

    def complete(self, messages: list[dict]) -> str:
        self.calls.append([dict(m) for m in messages])
        if not self.replies:
            raise AssertionError("the loop asked for more turns than the script has")
        return self.replies.pop(0)


class ParseActionTest(unittest.TestCase):
    def test_thought_and_action(self):
        thought, action = parse_action('Thought: look it up\nAction: echo(text="hi")')
        self.assertEqual(thought, "look it up")
        self.assertEqual(action.name, "echo")
        self.assertEqual(action.kwargs, {"text": "hi"})

    def test_positional_arguments(self):
        _, action = parse_action('Action: echo("hi")')
        self.assertEqual(action.args, ("hi",))

    def test_last_action_wins(self):
        _, action = parse_action('Action: echo("first")\nThought: again\nAction: echo("second")')
        self.assertEqual(action.args, ("second",))

    def test_finish(self):
        _, action = parse_action('Action: finish(answer="24")')
        self.assertEqual(action.name, "finish")
        self.assertEqual(action.kwargs, {"answer": "24"})

    def test_no_action_line(self):
        _, action = parse_action("Thought: I am not sure")
        self.assertIsNone(action)

    def test_unparseable_call_raises(self):
        with self.assertRaises(ValueError):
            parse_action("Action: echo(text=open('x'))")


class RegistryTest(unittest.TestCase):
    def test_binds_positional_and_keyword(self):
        reg = registry()
        _, action = parse_action('Action: echo("a")')
        self.assertEqual(reg.call(action), "a")

    def test_unknown_tool(self):
        reg = registry()
        _, action = parse_action('Action: nope(x="1")')
        with self.assertRaises(ToolError):
            reg.call(action)

    def test_missing_argument(self):
        reg = registry()
        _, action = parse_action("Action: echo()")
        with self.assertRaises(ToolError):
            reg.call(action)


class LoopTest(unittest.TestCase):
    def test_one_action_then_answer(self):
        model = ScriptedModel([
            'Thought: echo it back\nAction: echo(text="hi")',
            'Thought: done\nAction: finish(answer="hi")',
        ])
        run = Agent(model, registry()).run("say hi")
        self.assertEqual(run.stopped, Stop.FINISH)
        self.assertEqual(run.answer, "hi")
        self.assertEqual([s.action.name for s in run.steps], ["echo", "finish"])
        self.assertEqual(run.steps[0].observation, "hi")

    def test_observation_is_fed_back(self):
        model = ScriptedModel([
            'Action: echo(text="hi")',
            'Action: finish(answer="hi")',
        ])
        Agent(model, registry()).run("say hi")
        second_turn = model.calls[1]
        self.assertEqual(second_turn[-1], {"role": "user", "content": "Observation: hi"})
        self.assertIn("Tools:", second_turn[0]["content"])

    def test_failed_tool_becomes_an_observation(self):
        model = ScriptedModel([
            'Action: echo(text="hi")',
            'Action: nope(x="1")',
            'Action: finish(answer="hi")',
        ])
        run = Agent(model, registry()).run("say hi")
        self.assertEqual(run.stopped, Stop.FINISH)
        self.assertTrue(run.steps[1].observation.startswith("error:"))
        self.assertIsNotNone(run.steps[1].error)

    def test_max_steps_stops_a_loop_that_never_finishes(self):
        model = ScriptedModel(['Action: echo(text="again")'] * 3)
        run = Agent(model, registry(), max_steps=3).run("say hi")
        self.assertEqual(run.stopped, Stop.MAX_STEPS)
        self.assertIsNone(run.answer)
        self.assertEqual(len(run.steps), 3)

    def test_reply_without_an_action_stops_the_run(self):
        model = ScriptedModel(["Thought: I have no idea"])
        run = Agent(model, registry()).run("say hi")
        self.assertEqual(run.stopped, Stop.NO_ACTION)
        self.assertIn("no Action line", run.steps[0].error)

    def test_tools_can_be_switched_off(self):
        model = ScriptedModel(['Thought: use a tool\nAction: echo(text="hi")'])
        run = Agent(model, registry(), allow_tools=False).run("say hi")
        self.assertEqual(run.stopped, Stop.NO_TOOLS)
        self.assertEqual(len(model.calls), 1)

    def test_step_advances_one_turn_at_a_time(self):
        model = ScriptedModel([
            'Action: echo(text="hi")',
            'Action: finish(answer="hi")',
        ])
        agent = Agent(model, registry())
        agent.start("say hi")
        self.assertFalse(agent.done)
        agent.step()
        self.assertEqual(len(agent.steps), 1)
        self.assertFalse(agent.done)
        agent.step()
        self.assertTrue(agent.done)
        with self.assertRaises(RuntimeError):
            agent.step()


if __name__ == "__main__":
    unittest.main()
