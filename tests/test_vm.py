import unittest

from coldpage.proxy import ProxyStats, VMRouter, compact_chat_payload
from coldpage.vm import ContextVirtualMemory


class ContextVirtualMemoryTests(unittest.TestCase):
    def _filler_turn(self, idx: int) -> tuple[dict, dict]:
        topic = f"background topic {idx}"
        body = (
            f"Let us review {topic}. "
            + " ".join(f"segment_{idx}_{j} discusses general background history and context notes." for j in range(32))
        )
        return (
            {"role": "user", "content": f"Tell me about {topic}."},
            {"role": "assistant", "content": body},
        )

    def test_kv_prefix_stability_and_append_only_epochs(self):
        vm = ContextVirtualMemory(
            epoch_trigger=1200,
            working_target=450,
            hard_limit=2200,
            epoch_budget=1800,
            recall_budget=400,
            keep_recent=2,
            epistemic=True,
        )
        messages = [
            {"role": "system", "content": "You are a helpful local assistant."},
            {"role": "user", "content": "Project Aurora's primary database is Postgres."},
            {"role": "assistant", "content": "Noted: Project Aurora uses Postgres."},
        ]

        # Grow until Epoch 1 commits
        prefix_after_ep1 = None
        for i in range(1, 16):
            u, a = self._filler_turn(i)
            messages.append(u)
            asm = vm.assemble(messages)
            self.assertLessEqual(asm.active_tokens, 2200)
            if asm.epoch_committed and prefix_after_ep1 is None:
                prefix_after_ep1 = asm.messages[0]["content"]
                self.assertIn("[EPOCH 1", prefix_after_ep1)
            elif prefix_after_ep1 is not None and not asm.epoch_committed and not asm.major_compaction:
                # Inside an epoch, Zone 1 prefix must stay byte-identical for KV-cache reuse!
                self.assertEqual(asm.messages[0]["content"], prefix_after_ep1)
            elif prefix_after_ep1 is not None and asm.epoch_committed and not asm.major_compaction:
                # Across an epoch commit, Zone 1 must strictly APPEND (preserving prefix KV cache!)
                self.assertTrue(asm.messages[0]["content"].startswith(prefix_after_ep1))
                prefix_after_ep1 = asm.messages[0]["content"]
            messages.append(a)

        self.assertGreaterEqual(len(vm.epochs), 1)
        self.assertGreater(len(vm.cold.pages), 0)

    def test_epistemic_supersession_tentative_guard_and_ruled_out(self):
        vm = ContextVirtualMemory(
            epoch_trigger=900,
            working_target=300,
            hard_limit=1800,
            epoch_budget=1800,
            recall_budget=450,
            keep_recent=2,
            epistemic=True,
        )
        messages = [
            {"role": "system", "content": "Be accurate."},
            {"role": "user", "content": "Project Aurora's database is Postgres. Project Aurora's owner is Maya."},
            {"role": "assistant", "content": "Recorded Postgres and Maya for Project Aurora."},
            {"role": "user", "content": "Maybe we might consider DynamoDB hypothetically for Project Aurora."},
            {"role": "assistant", "content": "Keeping that as a tentative thought only."},
            {"role": "user", "content": "We ruled out MongoDB because of transaction limits."},
            {"role": "assistant", "content": "Noted: MongoDB is ruled out."},
        ]
        # Add filler to push initial turns into Epoch 1
        for i in range(1, 7):
            u, a = self._filler_turn(i)
            messages.extend([u, a])
            vm.assemble(messages)

        # Now revise database from Postgres to SQLite, and push into Epoch 2
        messages.append(
            {"role": "user", "content": "Actually, switch Project Aurora's database to SQLite instead of Postgres."}
        )
        messages.append({"role": "assistant", "content": "Switched Project Aurora's database to SQLite."})
        for i in range(7, 14):
            u, a = self._filler_turn(i)
            messages.extend([u, a])
            vm.assemble(messages)

        active_texts = [c.text for c in vm.state.active_commitments()]
        # SQLite is active; Postgres was superseded; tentative DynamoDB never entered active state!
        self.assertTrue(any("SQLite" in t for t in active_texts))
        self.assertFalse(any("primary database is Postgres" in t or "database is Postgres." in t for t in active_texts))
        self.assertFalse(any("DynamoDB" in t for t in active_texts))
        # Maya (unrevised attribute) and MongoDB (ruled out) both survive!
        self.assertTrue(any("Maya" in t for t in active_texts))
        self.assertTrue(any("MongoDB" in t for t in active_texts))
        self.assertGreaterEqual(vm.state.superseded_count(), 1)

        # Querying Postgres/Aurora triggers automatic Zone 3 page-in with SUPERSEDED annotation
        messages.append({"role": "user", "content": "Remind me what database Project Aurora uses and why we dropped MongoDB?"})
        asm = vm.assemble(messages)
        tail_content = asm.messages[-1]["content"]
        self.assertTrue(len(asm.recalled_pages) >= 1)
        self.assertIn("AUTO-RECALLED", tail_content)
        self.assertIn("SQLite", asm.messages[0]["content"] + tail_content)

    def test_automatic_page_fault_recalls_buried_fact_and_stays_quiet_on_chitchat(self):
        vm = ContextVirtualMemory(
            epoch_trigger=900,
            working_target=300,
            hard_limit=1800,
            recall_budget=500,
            keep_recent=2,
        )
        messages = [
            {"role": "system", "content": "Assistant"},
            {
                "role": "user",
                "content": (
                    "Here is an excerpt from the materials memo: Dr. Elena Vance measured the kiln fan "
                    "ceramic bearings at 420C continuous duty with clearance code XK-914."
                ),
            },
            {"role": "assistant", "content": "Got the materials memo excerpt."},
        ]
        for i in range(1, 10):
            u, a = self._filler_turn(i)
            messages.extend([u, a])
            vm.assemble(messages)

        # Generic follow-up should NOT trigger noisy page-ins
        chitchat = messages + [{"role": "user", "content": "Sounds great, let us keep going!"}]
        asm_quiet = vm.assemble(chitchat)
        self.assertEqual(asm_quiet.recalled_pages, [])
        self.assertNotIn("AUTO-RECALLED", asm_quiet.messages[-1]["content"])

        # Specific question about buried materials memo MUST auto-page-in without any tool call!
        query_msgs = messages + [
            {"role": "user", "content": "What clearance code and temperature did Elena Vance measure for the kiln fan?"}
        ]
        asm_hit = vm.assemble(query_msgs)
        self.assertGreaterEqual(len(asm_hit.recalled_pages), 1)
        self.assertIn("AUTO-RECALLED", asm_hit.messages[-1]["content"])
        self.assertIn("XK-914", asm_hit.messages[-1]["content"])
        self.assertIn("420C", asm_hit.messages[-1]["content"])

    def test_major_compaction_clears_obsolete_entries_from_zone1(self):
        vm = ContextVirtualMemory(
            epoch_trigger=700,
            working_target=250,
            hard_limit=1600,
            epoch_budget=320,  # Small epoch budget forces major compaction
            recall_budget=400,
            keep_recent=2,
            epistemic=True,
        )
        messages = [
            {"role": "system", "content": "System"},
            {"role": "user", "content": "Release codename is Falcon."},
            {"role": "assistant", "content": "Noted Falcon."},
        ]
        saw_major = False
        for i in range(1, 20):
            if i == 8:
                messages.append({"role": "user", "content": "Actually, release codename is now Kestrel instead of Falcon."})
                messages.append({"role": "assistant", "content": "Updated to Kestrel."})
            u, a = self._filler_turn(i)
            messages.extend([u, a])
            asm = vm.assemble(messages)
            if asm.major_compaction:
                saw_major = True

        self.assertTrue(saw_major)
        self.assertIn("COLDPAGE STATE SNAPSHOT", vm.snapshot_block)
        self.assertIn("Kestrel", vm.snapshot_block)
        self.assertNotIn("Release codename is Falcon.", vm.snapshot_block)
        self.assertGreaterEqual(vm.state.superseded_count(), 1)

    def test_vm_router_and_proxy_payload_tracking(self):
        router = VMRouter(epoch_trigger=900, working_target=300, hard_limit=1800, keep_recent=2)
        stats = ProxyStats()
        msgs = [
            {"role": "system", "content": "System"},
            {"role": "user", "content": "Primary host is atlas-node-7."},
            {"role": "assistant", "content": "Noted atlas-node-7."},
        ]
        for i in range(1, 10):
            u, a = self._filler_turn(i)
            msgs.extend([u, a])
            payload = {"model": "test", "messages": list(msgs), "stream": False}
            event, _, _, _ = compact_chat_payload(payload, "/api/chat", router)
            stats.record(event)
        snap = stats.snapshot(router)
        self.assertEqual(snap["mode"], "vm")
        self.assertEqual(snap["active_sessions"], 1)
        self.assertGreaterEqual(snap["epoch_commits"], 1)

    def test_dialogue_speaker_prefixes_never_cause_false_supersession(self):
        vm = ContextVirtualMemory(
            epoch_trigger=700, working_target=250, hard_limit=1600, keep_recent=2
        )
        messages = [
            {"role": "system", "content": "System"},
            {
                "role": "assistant",
                "content": "[Session 2 | 2022-12-22]\nMaria: I donated my old car to a homeless shelter yesterday.",
            },
            {"role": "user", "content": "John: Keep going, you're always an inspiration!"},
            {"role": "assistant", "content": "Maria: Yeah, it can be tough."},
        ]
        for i in range(1, 10):
            u, a = self._filler_turn(i)
            messages.extend([u, a])
            vm.assemble(messages)
        # Maria's casual reply must NEVER supersede her earlier car-donation page!
        car_page = next(p for p in vm.cold.pages if "donated my old car" in p.content)
        self.assertIsNone(car_page.superseded_note)
        # Casual "Keep going, you're always an inspiration!" must not pollute constraints
        active_texts = [c.text for c in vm.state.active_commitments()]
        self.assertFalse(any("Keep going" in t for t in active_texts))

    def test_zone3_recalled_pages_are_ordered_chronologically(self):
        vm = ContextVirtualMemory(
            epoch_trigger=700, working_target=250, hard_limit=2200, recall_budget=600, keep_recent=2
        )
        messages = [
            {"role": "system", "content": "System"},
            {"role": "user", "content": "Our ferry crossing record is 48:10."},
            {"role": "assistant", "content": "Logged ferry crossing time."},
        ]
        for i in range(1, 7):
            u, a = self._filler_turn(i)
            messages.extend([u, a])
            vm.assemble(messages)
        messages.append(
            {"role": "user", "content": "Update: our new ferry crossing record is 43:20."}
        )
        messages.append({"role": "assistant", "content": "Logged 43:20."})
        for i in range(7, 14):
            u, a = self._filler_turn(i)
            messages.extend([u, a])
            vm.assemble(messages)

        asm = vm.assemble(messages + [{"role": "user", "content": "What is our ferry crossing record?"}])
        tail = asm.messages[-1]["content"]
        self.assertIn("48:10", tail)
        self.assertIn("43:20", tail)
        # Newer turn (43:20) MUST appear after older turn (48:10) in chronological order!
        self.assertLess(tail.index("48:10"), tail.index("43:20"))

    def test_epoch_eviction_never_orphans_openai_tool_messages(self):
        vm = ContextVirtualMemory(
            epoch_trigger=700, working_target=250, hard_limit=2200, keep_recent=3
        )
        messages = [
            {"role": "system", "content": "Hermes system prompt."},
            {"role": "user", "content": "Inspect the repo files."},
        ]
        for i in range(6):
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": f"call_{i}_a", "type": "function", "function": {"name": "read", "arguments": f'{{"path":"f{i}a.py"}}'}},
                        {"id": f"call_{i}_b", "type": "function", "function": {"name": "read", "arguments": f'{{"path":"f{i}b.py"}}'}},
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": f"call_{i}_a",
                    "name": "read",
                    "content": f"def fn_{i}_a():\n" + "    x = 1\n" * 60,
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": f"call_{i}_b",
                    "name": "read",
                    "content": f"def fn_{i}_b():\n" + "    y = 2\n" * 60,
                }
            )
            messages.append({"role": "assistant", "content": f"Reviewed batch {i}."})
            messages.append({"role": "user", "content": f"Check batch {i + 1}."})
            asm = vm.assemble(messages)
            # Invariant: no role="tool" message may ever appear without a preceding assistant tool_calls
            for idx, msg in enumerate(asm.messages):
                if msg.get("role") == "tool":
                    # Find nearest non-tool predecessor
                    j = idx - 1
                    while j >= 0 and asm.messages[j].get("role") == "tool":
                        j -= 1
                    self.assertGreaterEqual(j, 0)
                    self.assertEqual(asm.messages[j].get("role"), "assistant")
                    self.assertTrue(asm.messages[j].get("tool_calls"))

    def test_epistemic_disabled_keeps_paging_but_drops_zone1_state(self):
        def build(epistemic):
            vm = ContextVirtualMemory(
                epoch_trigger=1200,
                working_target=450,
                hard_limit=2200,
                epoch_budget=1800,
                recall_budget=400,
                keep_recent=2,
                epistemic=epistemic,
            )
            messages = [
                {"role": "system", "content": "You are a helpful local assistant."},
                {"role": "user", "content": "Decision: Project Aurora's primary database is Postgres."},
                {"role": "assistant", "content": "Noted: Project Aurora uses Postgres."},
            ]
            for i in range(1, 12):
                u, a = self._filler_turn(i)
                messages.extend([u, a])
                vm.assemble(messages)
            asm = vm.assemble(messages + [{"role": "user", "content": "What database does Project Aurora use?"}])
            return vm, asm

        on_vm, _ = build(True)
        off_vm, off = build(False)
        self.assertGreater(len(on_vm.cold.pages), 0)
        self.assertEqual(len(on_vm.cold.pages), len(off_vm.cold.pages))
        self.assertTrue(on_vm.epochs or on_vm.snapshot_block)
        self.assertEqual(off_vm.epochs, [])
        self.assertEqual(off_vm.snapshot_block, "")
        self.assertEqual(off.messages[0]["content"], "You are a helpful local assistant.")
        self.assertIn("Postgres", off.messages[-1]["content"])

    def test_multimodal_list_content_preserved_without_crash(self):
        router = VMRouter(epoch_trigger=5000, working_target=2000, hard_limit=8000)
        img_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
        payload = {
            "model": "qwen4",
            "messages": [
                {"role": "system", "content": "You analyze images."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What color is this image?"},
                        {"type": "image_url", "image_url": {"url": img_url}},
                    ],
                },
            ],
        }
        outcome = compact_chat_payload(payload, "/v1/chat/completions", router)
        self.assertIsNotNone(outcome)
        user_content = payload["messages"][-1]["content"]
        self.assertIsInstance(user_content, list)
        self.assertTrue(any(p.get("type") == "image_url" and p["image_url"]["url"] == img_url for p in user_content))

    def test_splash_prefix_stability_no_thrashing_with_large_turns(self):
        # Repro of large 4k-token turns exceeding keep_recent budget:
        # Must NOT thrash/commit on consecutive turns and must keep sent prefix byte-exact between epochs.
        vm = ContextVirtualMemory(
            epoch_trigger=12000,
            working_target=4000,
            hard_limit=18000,
            recall_budget=1500,
            keep_recent=8,
            sticky_recall=True,
            freeze_zone2=True,
            zone2_thinking="drop",
        )
        messages = [{"role": "system", "content": "You are a concise assistant."}]
        prev_msgs = None
        epoch_turns = []
        for t in range(1, 13):
            blob = " ".join(f"log_{t:02d}_entry_{i:04d}=val_{(i * t) % 997}" for i in range(600))
            if t == 2:
                user_text = f"DECISION: Deploy release v4.9.2 to us-west-2.\n{blob}"
            else:
                user_text = f"Batch {t}:\n{blob}"
            messages.append({"role": "user", "content": user_text})
            asm = vm.assemble(messages)
            if asm.epoch_committed:
                epoch_turns.append(t)
            elif prev_msgs is not None:
                # On every non-epoch turn, every previously sent message must remain 100% byte-identical!
                self.assertEqual(asm.messages[: len(prev_msgs)], prev_msgs)
            prev_msgs = [dict(m) for m in asm.messages]
            messages.append({"role": "assistant", "content": f"Ack batch {t}."})
        # Must have committed at least once, and NEVER on consecutive turns (no thrashing!)
        self.assertGreaterEqual(len(epoch_turns), 2)
        for a, b in zip(epoch_turns, epoch_turns[1:]):
            self.assertGreaterEqual(b - a, 2, f"Consecutive epoch thrashing on turns {a} and {b}")
        # Turn 2 decision must be present in the assembled prompt (either sticky-recalled in Zone 2 or recalled in Zone 3)
        final = vm.assemble(messages + [{"role": "user", "content": "Where did we decide to deploy release v4.9.2?"}])
        self.assertTrue(any("us-west-2" in str(m.get("content", "")) for m in final.messages))


class ToolLoopUserTurnTests(unittest.TestCase):
    def test_tool_loop_eviction_keeps_a_user_turn(self):
        # Splash rejects prompts with no user message; a long tool loop must not evict the only one.
        for freeze in (False, True):
            vm = ContextVirtualMemory(
                epoch_trigger=2000, working_target=800, hard_limit=4000, keep_recent=6, freeze_zone2=freeze
            )
            msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "fix the bug please"}]
            for i in range(40):
                msgs.append({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
                })
                msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": "x" * 600})
                out = vm.assemble(msgs).messages
                roles = [m["role"] for m in out]
                assert "user" in roles, (freeze, i, roles)
                assert out[roles.index("user")]["content"] == "fix the bug please"
                assert roles[roles.index("user") + 1] != "tool"
            assert vm.epochs or vm._working_start > 1
