"""Who answers the typed questions: a Bobcat server, the public Hugging Face Space, or a stub.

Every policy returns (label, probability of the label, billed input tokens, HTTP status).
A failed request is counted and answered by the first option, never hidden.
"""

from __future__ import annotations

import json
import os
import time


class BobcatPolicy:
    """A TypeSafe-compatible Bobcat server (POST /v1/systemone)."""

    def __init__(self, url: str | None = None, model: str = "bobcat-flash-1.1"):
        from demos.bobcat_client import BobcatClient

        self.client = BobcatClient(url or os.environ.get("BOBCAT_URL"), model=model)

    def choose(self, state: str, instructions: str, options: dict[str, str]):
        questions = {"action": {"type": "choice", "instructions": instructions,
                                "criteria": {k: (v or None) for k, v in options.items()}}}
        for attempt in range(6):  # a dropped connection is retried; it never becomes a move
            reply = self.client.ask(state, questions)
            if reply["status"] != 0:
                break
            time.sleep(2 * (attempt + 1))
        else:
            raise ConnectionError(f"Bobcat server unreachable: {reply.get('detail')}")
        tokens = int((reply.get("usage") or {}).get("input_tokens") or 0)
        answer = (reply.get("answers") or {}).get("action")
        if reply["status"] != 200 or not answer:
            return next(iter(options)), None, tokens, reply["status"]
        label = answer["choice"]
        self.last_probs = answer.get("probabilities")
        return label, answer["probabilities"].get(label), tokens, 200


def ask_many(client, state: str, questions: dict) -> tuple[dict, int, int]:
    """Several Choice questions in one request (the state is billed once): answers, tokens, status."""
    for attempt in range(6):
        reply = client.ask(state, questions)
        if reply["status"] != 0:
            break
        time.sleep(2 * (attempt + 1))
    else:
        raise ConnectionError(f"Bobcat server unreachable: {reply.get('detail')}")
    tokens = int((reply.get("usage") or {}).get("input_tokens") or 0)
    return (reply.get("answers") or {}), tokens, reply["status"]


class SpacePolicy:
    """The public Space (development only: slower per call, free GPU quota)."""

    def __init__(self, space: str = "sanghwa-na/bobcat-flash", model: str = "bobcat-flash-1.1"):
        from gradio_client import Client

        self.client = Client(space, verbose=False)
        self.model = model

    def choose(self, state: str, instructions: str, options: dict[str, str]):
        body = json.dumps({"model": self.model, "state": state, "questions": {
            "action": {"type": "choice", "instructions": instructions,
                       "criteria": {k: (v or None) for k, v in options.items()}}}},
            ensure_ascii=False)
        try:
            out = json.loads(self.client.predict(body, self.model, api_name="/decide"))
            run = out["runs"][0]
            reply = run["body"] if isinstance(run["body"], dict) else json.loads(run["body"])
        except Exception:  # noqa: BLE001 - a failed call is counted, not raised
            return next(iter(options)), None, 0, 0
        if run["status"] != 200:
            return next(iter(options)), None, 0, run["status"]
        answer = reply["answers"]["action"]
        tokens = int(reply.get("usage", {}).get("input_tokens") or 0)
        return answer["choice"], answer["probabilities"].get(answer["choice"]), tokens, 200


class StubPolicy:
    """Development only: takes the first option whose label contains a preferred word."""

    def __init__(self, prefer: list[str] | None = None):
        self.prefer = prefer or []

    def choose(self, state: str, instructions: str, options: dict[str, str]):
        for word in self.prefer:
            for label in options:
                if word in label:
                    return label, None, 0, 200
        return next(iter(options)), None, 0, 200


class RandomPolicy:
    """Control run: the same harness and options, every answer drawn at random (no model)."""

    def __init__(self, seed: int = 20260929):
        import random

        self.rng = random.Random(seed)

    def choose(self, state: str, instructions: str, options: dict[str, str], kind: str = ""):
        self.last_probs = {k: 1 / len(options) for k in options}
        return self.rng.choice(list(options)), 1 / len(options), 0, 200

    def ask_many(self, state: str, questions: dict):
        answers = {}
        for key, q in questions.items():
            if q["type"] == "noul":
                answers[key] = {"noul": self.rng.random()}
                continue
            weights = {k: self.rng.random() for k in q["criteria"]}
            total = sum(weights.values()) or 1.0
            probs = {k: w / total for k, w in weights.items()}
            answers[key] = {"choice": max(probs, key=probs.get), "probabilities": probs}
        return answers, 0, 200


class SplitPolicy:
    """Development: one policy for overworld/prompt decisions, another for battles."""

    def __init__(self, overworld, battle):
        self.overworld, self.battle = overworld, battle

    def ask_many(self, state: str, questions: dict):
        return ask_many(self.overworld.client, state, questions)

    def choose(self, state: str, instructions: str, options: dict[str, str], kind: str = ""):
        policy = self.battle if kind == "battle" else self.overworld
        out = policy.choose(state, instructions, options)
        self.last_probs = getattr(policy, "last_probs", None)
        self.last_model = getattr(getattr(policy, "client", None), "model", None)
        return out


class PanelPolicy:
    """Every request goes through here: the state is sent as panels (tui.py, unless
    POKEMON_PANELS=0), and the last request and its answers are kept for the decision log."""

    def __init__(self, inner, where):
        self.inner, self.where = inner, where  # where(): the player's (x, y) for the title
        self.panels = os.environ.get("POKEMON_PANELS", "1") != "0"
        self.last: dict = {}

    def _state(self, state: str) -> str:
        if not self.panels:
            return state
        from demos.pokemon.tui import tui

        x, y = self.where()
        return tui(state, x, y)

    def choose(self, state: str, instructions: str, options: dict[str, str], kind: str = ""):
        sent = self._state(state)
        try:
            out = self.inner.choose(sent, instructions, options, kind=kind)
        except TypeError:  # policies that do not route by kind
            out = self.inner.choose(sent, instructions, options)
        model = getattr(self.inner, "last_model", None) or getattr(getattr(self.inner, "client", None), "model", None)
        self.last = {"state": sent, "instructions": instructions, "probs": getattr(self.inner, "last_probs", None),
                     "model": model}
        return out

    def ask_many(self, state: str, questions: dict):
        sent = self._state(state)
        answers, tokens, status = self.inner.ask_many(sent, questions)
        model = getattr(getattr(getattr(self.inner, "overworld", self.inner), "client", None), "model", None)
        self.last = {"state": sent, "answers": answers, "model": model,
                     "instructions": {k: q.get("instructions") for k, q in questions.items()}}
        return answers, tokens, status
