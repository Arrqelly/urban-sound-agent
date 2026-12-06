import json
import unittest

from langchain_core.messages import AIMessage, ToolMessage

from agent import analyze_request


def call(name, args, index):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"tool-{index}"}])


class ScriptedModel:
    """Подставляет ответы LLM, чтобы проверять граф без API-ключа."""

    def __init__(self, replies):
        self.replies = iter(replies)
        self.history = []

    def bind_tools(self, tools, *, tool_choice):
        return self

    def invoke(self, messages):
        self.history.append(messages)
        return next(self.replies)


class TestRecording:
    duration = 10
    settings = {"class_names": ["siren", "car_horn"]}

    def classify_clip(self, start=0, duration=4):
        if not 0 <= start < self.duration:
            raise ValueError("Начало вне записи.")
        return {"start": start, "end": min(start + duration, self.duration),
                "label": "siren", "needs_review": start == 4}

    def scan_recording(self):
        return [self.classify_clip(start) for start in range(0, self.duration, 4)]


class AgentTest(unittest.TestCase):
    def test_requested_clip_preserves_tool_arguments_and_result(self):
        model = ScriptedModel([call("classify_clip", {"start_seconds": 4, "duration_seconds": 2}, 1),
                               AIMessage(content="В интервале 4–6 с возможна сирена.")])
        answer, steps, windows = analyze_request(model, TestRecording(), "Что звучит между 4 и 6 с?")

        self.assertIn("4–6", answer)
        self.assertEqual(steps, [("classify_clip", "success")])
        self.assertEqual(windows, [{"start": 4, "end": 6, "label": "siren", "needs_review": True}])
        observation = model.history[1][-1]
        self.assertIsInstance(observation, ToolMessage)
        self.assertEqual(json.loads(observation.content)["windows"], windows)

    def test_full_scan_and_follow_up_on_uncertain_clip(self):
        model = ScriptedModel([call("scan_recording", {}, 1),
                               call("classify_clip", {"start_seconds": 5}, 2),
                               AIMessage(content="Интервал 4–8 с стоит переслушать.")])
        _, steps, windows = analyze_request(model, TestRecording(), "Найди сирену и проверь спорный участок.")

        self.assertEqual([name for name, _ in steps], ["scan_recording", "classify_clip"])
        self.assertEqual([(w["start"], w["end"]) for w in windows], [(0, 4), (4, 8), (8, 10), (5, 9)])
        self.assertTrue(windows[1]["needs_review"])

    def test_does_not_return_an_answer_without_tool_evidence(self):
        model = ScriptedModel([call("classify_clip", {"start_seconds": 50}, 1),
                               AIMessage(content="Якобы слышна сирена.")])
        with self.assertRaisesRegex(RuntimeError, r"classify_clip \(error\)"):
            analyze_request(model, TestRecording(), "Что в 50 с?")

    def test_tool_loop_is_bounded(self):
        model = ScriptedModel([call("scan_recording", {}, i) for i in range(4)])
        _, steps, _ = analyze_request(model, TestRecording(), "Проанализируй запись.")
        self.assertEqual(len(steps), 3)


if __name__ == "__main__":
    unittest.main()
