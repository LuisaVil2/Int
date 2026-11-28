import json
from contextlib import nullcontext
from types import SimpleNamespace

from src.simulation import text_bench
from src.simulation.schemas import Corpus, Scenario
from src.translate import Translation


def _corpus():
    return Corpus(scenarios=(Scenario.model_validate({
        "fictional": True,
        "id": "text-only-example",
        "title": "Fictional example",
        "specialty": "primary_care",
        "difficulty": "basic",
        "speakers": [
            {"id": "doctor", "role": "clinician", "language": "en"},
            {"id": "patient", "role": "patient", "language": "es"},
        ],
        "turns": [
            {"id": "one", "speaker_id": "doctor", "source_language": "en",
             "asr_language": "mixed", "text": "Raise your left arm.",
             "reference": "Levante el brazo izquierdo."},
            {"id": "two", "speaker_id": "patient", "source_language": "es",
             "text": "No tengo fiebre.", "reference": "I do not have a fever."},
            {"id": "three", "speaker_id": "patient", "source_language": "es",
             "event": "interruption", "text": "Me duele…", "review_expected": True},
        ],
    }),))


def test_uses_authored_text_and_language_and_keeps_alerts_separate():
    class Translator:
        def __init__(self):
            self.calls = []

        def translate(self, *args):
            self.calls.append(args)
            if args[1] == "en":
                return Translation(text="Levante el brazo derecho.", target_lang="es")
            return Translation(text="I haven't got a fever.", target_lang="en")

    first, second = Translator(), Translator()
    left = text_bench.evaluate(_corpus(), first)
    right = text_bench.evaluate(_corpus(), second)
    assert first.calls == second.calls == [
        ("Raise your left arm.", "en", "", ""),
        ("No tengo fiebre.", "es", "", ""),
    ]
    assert left["excluded"] == right["excluded"] == [
        {"scenario_id": "text-only-example", "turn_id": "three", "reason": "capture_interruption"},
    ]
    assert left["total"]["turns_with_candidate"] == 2
    assert left["total"]["translation_ms"]["n"] == 2
    assert left["total"]["qualified_human_review"] is None
    assert left["by_direction"]["en->es"]["turns_flagged_for_review"] == 1
    assert left["by_direction"]["es->en"]["turns_flagged_for_review"] == 0
    assert left["turns"][0]["text"] == "Levante el brazo derecho."


def test_captures_cloud_attempt_even_when_adapter_returns_unclear(monkeypatch):
    raw = json.dumps({"target_lang": "es", "text": "Levante el brazo derecho.",
                      "confidence": 0.99, "needs_clarification": False})
    cloud = text_bench.ObservedDeepSeek.__new__(text_bench.ObservedDeepSeek)
    cloud.attempts = []
    monkeypatch.setattr(cloud, "_call", lambda *_: raw)
    record = text_bench.evaluate(_corpus(), cloud)
    assert record["turns"][0]["attempts"][0]["rule_flags"]
    assert record["turns"][1]["status"] == "unavailable"
    assert len(record["turns"][1]["attempts"]) == 2
    assert record["turns"][1]["attempts"][0]["reported_target"] == "es"


def test_external_opt_in_and_missing_key_are_separate_blockers(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-secret")

    def forbid_network():
        raise AssertionError("Provider initialized without permission or credentials")

    monkeypatch.setattr(text_bench, "ObservedDeepSeek", forbid_network)
    first = tmp_path / "guard.json"
    assert text_bench.main(["--engine", "deepseek", "--output", str(first)]) == 1
    payload = first.read_text(encoding="utf-8")
    assert "test-secret" not in payload
    assert json.loads(payload)["engines"]["deepseek"]["reason"] == "external_not_enabled"

    monkeypatch.delenv("DEEPSEEK_API_KEY")
    second = tmp_path / "no-key.json"
    assert text_bench.main(["--engine", "deepseek", "--allow-external",
                            "--output", str(second)]) == 1
    assert json.loads(second.read_text(encoding="utf-8"))["engines"]["deepseek"]["reason"] == "api_key_missing"


def test_missing_weights_block_startup_without_importing_model_dependencies(tmp_path):
    report = tmp_path / "no-weights.json"
    assert text_bench.main(["--engine", "opus-mt", "--models", str(tmp_path),
                            "--output", str(report)]) == 1
    assert json.loads(report.read_text(encoding="utf-8"))["engines"]["opus-mt"]["reason"] == "model_files_missing"


def test_incomplete_weights_are_reported_separately(tmp_path):
    model = tmp_path / "en-es"
    model.mkdir()
    for name in ("config.json", "source.spm", "target.spm", "vocab.json", "pytorch_model.bin"):
        (model / name).touch()
    report = tmp_path / "incomplete-weights.json"
    assert text_bench.main(["--engine", "opus-mt", "--models", str(tmp_path),
                            "--output", str(report)]) == 1
    reason = json.loads(report.read_text(encoding="utf-8"))["engines"]["opus-mt"]["reason"]
    assert reason == "model_checksum_mismatch"


def test_opus_uses_direction_and_routes_truncated_text_to_review():
    class Tokenizer:
        def __call__(self, text, *, return_tensors, truncation):
            assert return_tensors == "pt" and truncation is False
            return {"input_ids": SimpleNamespace(shape=(1, len(text.split())))}

        def decode(self, tokens, *, skip_special_tokens):
            assert skip_special_tokens
            return tokens

    class Generator:
        config = SimpleNamespace(max_position_embeddings=6)

        def __init__(self, size, output):
            self.generated = SimpleNamespace(shape=(1, size))
            self.output = output

        def generate(self, *, input_ids, do_sample, max_new_tokens):
            assert not do_sample and max_new_tokens == 5

            class Output:
                shape = self.generated.shape

                def __getitem__(_, index):
                    assert index == 0
                    return self.output

            return Output()

    local = text_bench.OpusMT.__new__(text_bench.OpusMT)
    local.torch = SimpleNamespace(inference_mode=nullcontext)
    local.models = {
        "en": (Tokenizer(), Generator(3, "Sin fiebre.")),
        "es": (Tokenizer(), Generator(6, "An incomplete answer")),
    }
    assert local.translate("No fever.", "en", "", "").text == "Sin fiebre."
    assert local.translate("Sin fiebre.", "es", "", "").needs_clarification
    assert local.translate("A source too long for the tokenizer.", "en", "", "").needs_clarification
    assert local.translate("Yes.", "unknown", "", "").target_lang is None
