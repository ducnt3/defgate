"""One episode: question -> tool calls -> final JSON, with a full transcript for grading and audit.

The protocol is plain text JSON (no vendor tool-calling), so every backend runs the identical loop.
Only action + input are fed back: re-sending free-text reasoning trips the provider's reasoning-extraction guard.
"""
import json
import re
import time

FINAL_TYPES = {"answer", "clarify", "abstain"}
# Fixed strings the loop itself shows the model.
EN = {"question": "User question:", "you": "You", "result": "Result of", "next": "Return the JSON object for the next turn.",
      "last": "(This is the last turn: action \"final\" is required.)",
      "bad_json": "Error: reply with exactly one JSON object that has an action key.",
      "bad_final": "Error: final.input.type must be answer, clarify or abstain."}


def parse_action(text):
    """First JSON object in the reply; None if there is none."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    raw = m.group(0)
    for end in range(len(raw), 0, -1):  # tolerate trailing text after the object
        if raw[end - 1] != "}":
            continue
        try:
            return json.loads(raw[:end])
        except json.JSONDecodeError:
            continue
    return None


def render_transcript(question, steps, texts=EN):
    parts = [f"{texts['question']}\n{question}\n"]
    for s in steps:
        shown = {k: v for k, v in s["action"].items() if k in ("action", "input")}  # never echo free-text reasoning back
        parts.append(f"[{texts['you']}]: {json.dumps(shown, ensure_ascii=False)}")
        parts.append(f"[{texts['result']} {s['action'].get('action')}]: {s['observation']}")
    parts.append(f"\n{texts['next']}")
    return "\n".join(parts)


def run_episode(question, system_prompt, tools, backend, max_turns=12, texts=EN):
    steps, usage, started = [], [], time.time()
    final, failure = None, None
    for turn in range(max_turns):
        system_note = "\n" + texts["last"] if turn == max_turns - 1 else ""
        try:
            reply, u = backend.complete(system_prompt, render_transcript(question, steps, texts) + system_note)
        except Exception as e:  # backend failure ends the episode; graded as a run error, not a model answer
            failure = f"backend: {e}"[:500]
            break
        usage.append(u)
        action = parse_action(reply)
        if not action or "action" not in action:
            steps.append({"action": {"action": "invalid", "raw": reply[:500]},
                          "observation": texts["bad_json"]})
            continue
        if action["action"] == "final":
            fin = action.get("input") or {}
            if fin.get("type") in FINAL_TYPES:
                final = fin
                steps.append({"action": action, "observation": None})
                break
            steps.append({"action": action, "observation": texts["bad_final"]})
            continue
        obs = tools.call(action["action"], action.get("input"))
        steps.append({"action": action, "observation": obs})
    if final is None and failure is None:
        failure = "no_final"
    return {"final": final, "failure": failure, "steps": steps, "usage": usage,
            "turns": len(usage), "seconds": round(time.time() - started, 1)}
