import json
import unittest

from coldpage.vm import ContextVirtualMemory


def _filler(idx: int) -> tuple[dict, dict]:
    body = " ".join(f"segment_{idx}_{j} covers general background notes." for j in range(30))
    return (
        {"role": "user", "content": f"Tell me about background topic {idx}."},
        {"role": "assistant", "content": body, "reasoning_content": f"thinking about topic {idx}"},
    )


def _conversation_prompts(**vm_kwargs) -> list[tuple[list[dict], bool]]:
    """Run a chat with a buried fact and recall-triggering questions; return (prompt, epoch) per turn."""
    vm = ContextVirtualMemory(
        epoch_trigger=1600, working_target=700, hard_limit=2600, recall_budget=400, keep_recent=2, **vm_kwargs
    )
    messages = [
        {"role": "system", "content": "You are a helpful local assistant."},
        {"role": "user", "content": "Remember: the Falcon release codename is BLUEHERON."},
        {"role": "assistant", "content": "Noted, the Falcon codename is BLUEHERON."},
    ]
    out = []
    for i in range(1, 14):
        u, a = _filler(i)
        if i % 3 == 0:
            u = {"role": "user", "content": "What is the Falcon release codename BLUEHERON again?"}
        messages.append(u)
        asm = vm.assemble(messages)
        out.append((asm.messages, asm.epoch_committed or asm.major_compaction))
        messages.append(a)
    return out


def _serialize(msgs: list[dict]) -> list[str]:
    return [json.dumps(m, sort_keys=True) for m in msgs]


class HybridModeTests(unittest.TestCase):
    def test_defaults_are_unchanged(self):
        """Passing the new options at their defaults must give byte-identical prompts."""
        base = _conversation_prompts()
        explicit = _conversation_prompts(sticky_recall=False, zone2_thinking="last")
        self.assertEqual([_serialize(p) for p, _ in base], [_serialize(p) for p, _ in explicit])

    def test_default_mode_rewrites_the_previous_turn(self):
        """Documents the behaviour sticky recall fixes: without it, some prompt is not a pure extension."""
        prompts = _conversation_prompts()
        rewrites = 0
        for (prev, _), (cur, epoch) in zip(prompts, prompts[1:]):
            if epoch:
                continue
            prev_s, cur_s = _serialize(prev), _serialize(cur)
            if cur_s[: len(prev_s) - 1] != prev_s[:-1]:
                rewrites += 1
        self.assertGreater(rewrites, 0)

    def test_sticky_recall_and_dropped_thinking_make_prompts_append_only(self):
        prompts = _conversation_prompts(sticky_recall=True, zone2_thinking="drop")
        recalled = checked = 0
        for (prev, _), (cur, epoch) in zip(prompts, prompts[1:]):
            if "[AUTO-RECALLED" in prev[-1]["content"]:
                recalled += 1
            if epoch:
                continue
            checked += 1
            prev_s, cur_s = _serialize(prev), _serialize(cur)
            # Everything sent last turn (including its recall-augmented query) is an exact prefix now.
            self.assertEqual(cur_s[: len(prev_s)], prev_s)
        self.assertGreater(recalled, 0)
        self.assertGreater(checked, 3)

    def test_sticky_recall_does_not_repeat_pages_already_in_zone2(self):
        prompts = _conversation_prompts(sticky_recall=True, zone2_thinking="drop")
        for msgs, _ in prompts:
            text = "\n".join(m["content"] for m in msgs if m["role"] == "user")
            self.assertLessEqual(text.count("[turn 1 (user)]"), 1)

    def test_zone2_thinking_modes(self):
        def thinking_counts(mode):
            return [sum("reasoning_content" in m for m in p) for p, _ in _conversation_prompts(zone2_thinking=mode)]

        self.assertTrue(all(c == 0 for c in thinking_counts("drop")))
        self.assertTrue(all(c <= 1 for c in thinking_counts("last")))
        self.assertGreater(max(thinking_counts("keep")), 1)
        with self.assertRaises(ValueError):
            ContextVirtualMemory(zone2_thinking="sometimes")

    def test_reasoning_field_is_counted_and_dropped(self):
        # Hermes and other OpenRouter-style clients send thinking as `reasoning`, which Splash renders
        # into the prompt. It must be counted like reasoning_content and dropped in drop mode.
        from coldpage.session import estimate_request_tokens

        plain = [{"role": "assistant", "content": "ok"}]
        with_reasoning = [{"role": "assistant", "content": "ok", "reasoning": "step " * 2000}]
        self.assertGreater(estimate_request_tokens(with_reasoning), estimate_request_tokens(plain) + 2000)

        vm = ContextVirtualMemory(epoch_trigger=100000, working_target=50000, hard_limit=120000, zone2_thinking="drop")
        messages = [{"role": "system", "content": "sys"}]
        for i in range(6):
            messages.append({"role": "user", "content": f"q{i}"})
            messages.append({"role": "assistant", "content": f"a{i}", "reasoning": f"long thought {i} " * 50})
        messages.append({"role": "user", "content": "next"})
        asm = vm.assemble(messages)
        self.assertFalse(any("reasoning" in m for m in asm.messages))

    def test_calibration_corrects_for_unseen_prompt_text(self):
        vm = ContextVirtualMemory()
        msgs = [{"role": "user", "content": "a" * 35000}]
        vm.calibrate(msgs, None, provider_prompt_tokens=30000)
        self.assertLess(vm.bytes_per_token, 2.5)


if __name__ == "__main__":
    unittest.main()
