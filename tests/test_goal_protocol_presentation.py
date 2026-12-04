import json

import pytest

from gptty.goal import GoalSignal, completion_checkpoint_error, parse_goal_response


CHECKPOINT = json.dumps({
    "summary": "done",
    "completed": ["verified"],
    "decisions": [],
    "pending": [],
    "next": "none",
}, separators=(",", ":"))


@pytest.mark.parametrize("status,checkpoint", [
    ("GPTTY_GOAL: COMPLETE", "GPTTY_CHECKPOINT: " + CHECKPOINT),
    ("GPTTY_GOAL: COMPLETE", "<escape>GPTTY_CHECKPOINT: " + CHECKPOINT + "</escape>"),
    ("GPTTY_GOAL: COMPLETE", "GPTTY_CHECKPOINT: <escape>" + CHECKPOINT + "</escape>"),
    (r"GPTTY\_GOAL: COMPLETE", r"GPTTY\_CHECKPOINT: <escape>" + CHECKPOINT + "</escape>"),
    ("<escape>GPTTY_GOAL: COMPLETE</escape>", "<escape>GPTTY_CHECKPOINT: " + CHECKPOINT + "</escape>"),
])
def test_goal_presentation_escape(status, checkpoint):
    parsed = parse_goal_response(status + "\n" + checkpoint + "\n\nvisible body")
    assert parsed.signal is GoalSignal.COMPLETE
    assert parsed.body == "visible body"
    assert completion_checkpoint_error(parsed) is None


@pytest.mark.parametrize("checkpoint", [
    "GPTTY_CHECKPOINT: <escape>not JSON</escape>",
    "GPTTY_CHECKPOINT: <escape>{}</escape>",
    "GPTTY_CHECKPOINT: " + CHECKPOINT.replace('"pending":[]', '"pending":["unfinished"]'),
])
def test_presentation_escape_does_not_bypass_completion(checkpoint):
    parsed = parse_goal_response("GPTTY_GOAL: COMPLETE\n" + checkpoint + "\nbody")
    assert completion_checkpoint_error(parsed)
    assert parsed.body == "body"


def test_goal_protocol_not_recognized_outside_header():
    text = "ordinary prose\nGPTTY_GOAL: COMPLETE\nGPTTY_CHECKPOINT: " + CHECKPOINT
    parsed = parse_goal_response(text)
    assert parsed.signal is None
    assert parsed.body == text
