"""Compare translators on identical fictional text, outside the live engine."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
from pathlib import Path
from time import perf_counter
from typing import Protocol

from pydantic import ValidationError

from ..segmentation import detect_lang
from ..translate import DeepSeekTranslator, Translation, _ProviderTranslation
from .qa import check_turn
from .schemas import Corpus, Interpretation, OPPOSITE, SeverityPolicy

CORPUS = Path(__file__).resolve().parents[2] / "data" / "simulation" / "scenarios.json"
OPUS_REVISIONS = {
    "en-es": ("5bc4493d463cf000c1f0b50f8d56886a392ed4ab",
              "befce0f620e8e63f83bbb7f0818eb51d541cba28057a7cc14b00466d85c4994c"),
    "es-en": ("c96e2c5399ebfae4fc43d9669556b9afa74bb69d",
              "586a4e69e0804459ac7c176a5dc76852652100d9af1ee0db796de719899a5deb"),
}


class TextTranslator(Protocol):
    def translate(self, text: str, language: str, terminology: str, context: str) -> Translation: ...


class ModelChecksumMismatch(ValueError):
    """The downloaded weights are incomplete or from a different revision."""


class OpusMT:
    """Marian with local weights, explicit language direction and CPU inference."""

    def __init__(self, model_dir: Path, threads: int):
        self.checkpoints = {}
        for pair, (revision, checksum) in OPUS_REVISIONS.items():
            model_path = model_dir / pair
            required = ("config.json", "source.spm", "target.spm", "vocab.json", "pytorch_model.bin")
            if any(not (model_path / name).is_file() for name in required):
                raise FileNotFoundError(model_path)
            with (model_path / "pytorch_model.bin").open("rb") as weights:
                if hashlib.file_digest(weights, "sha256").hexdigest() != checksum:
                    raise ModelChecksumMismatch(pair)
            self.checkpoints[pair] = {"model": f"Helsinki-NLP/opus-mt-{pair}",
                                      "revision": revision, "weights_sha256": checksum}

        import torch
        import transformers
        from transformers import MarianMTModel, MarianTokenizer

        self.dependencies = {"torch": str(torch.__version__), "transformers": transformers.__version__}
        self.torch = torch
        torch.set_num_threads(threads)
        self.models = {}
        for source, target in OPPOSITE.items():
            model_path = model_dir / f"{source}-{target}"
            tokenizer = MarianTokenizer.from_pretrained(model_path, local_files_only=True)
            model = MarianMTModel.from_pretrained(
                model_path, local_files_only=True, use_safetensors=False,
            ).eval()
            self.models[source] = (tokenizer, model)

    def translate(self, text: str, language: str, _terminology: str, _context: str) -> Translation:
        target = OPPOSITE.get(language)
        unclear = Translation(target_lang=target, text="<UNCLEAR>", needs_clarification=True)
        if target is None or not text.strip():
            return unclear
        tokenizer, model = self.models[language]
        tokens = tokenizer(text, return_tensors="pt", truncation=False)
        limit = model.config.max_position_embeddings
        if tokens["input_ids"].shape[-1] > limit:
            return unclear
        with self.torch.inference_mode():
            generated = model.generate(**tokens, do_sample=False, max_new_tokens=limit - 1)
        # Marian's forced EOS at the limit does not establish completeness.
        if generated.shape[-1] >= limit:
            return unclear
        translated = tokenizer.decode(generated[0], skip_special_tokens=True).strip()
        if not translated:
            return unclear
        return Translation(target_lang=target, text=translated)


class ObservedDeepSeek(DeepSeekTranslator):
    """Record structured candidates before the existing adapter filters them."""

    def __init__(self):
        super().__init__()
        self.attempts: list[Translation | None] = []

    def _validate(self, raw: str, source_lang: str | None) -> Translation | None:
        try:
            self.attempts.append(_ProviderTranslation.model_validate_json(raw))
        except ValidationError:
            self.attempts.append(None)
        return super()._validate(raw, source_lang)

    def translate(self, *args, **kwargs) -> Translation:
        self.attempts.clear()
        return super().translate(*args, **kwargs)


def _assess(turn, result, target, role, policy):
    candidate = Interpretation(text=result.text, target_language=result.target_lang)
    flags = check_turn(turn, (candidate,), target, role, accepted=False, policy=policy)
    detected = detect_lang(result.text) if not result.needs_clarification else None
    shared_short = result.text.strip().casefold().rstrip(".!?") in {"no", "ok", "okay"}
    reasons = [flag.rule for flag in flags]
    if detected is not None and detected != target and not shared_short:
        reasons.append("text_language_mismatch")
    if result.needs_clarification:
        reasons.append("adapter_requested_review")
    if turn.review_expected:
        reasons.append("fixture_requires_review")
    return {
        "text": result.text,
        "reported_target": result.target_lang,
        "detected_language": detected,
        "rule_flags": [flag.model_dump(mode="json") for flag in flags],
        "review_reasons": reasons,
    }


def _summarize(rows):
    durations = sorted(row["translation_ms"] for row in rows if row["translation_ms"] is not None)
    return {
        "turns": len(rows),
        "turns_with_candidate": sum(row["status"] != "unavailable" for row in rows),
        "turns_flagged_for_review": sum(bool(row["review_reasons"]) for row in rows),
        "turns_with_rules_before_adapter_review": sum(
            any(attempt and attempt["rule_flags"] for attempt in row["attempts"]) for row in rows
        ),
        "translation_ms": {
            "n": len(durations),
            "p50": durations[math.ceil(0.50 * len(durations)) - 1] if durations else None,
            "p95": durations[math.ceil(0.95 * len(durations)) - 1] if durations else None,
        },
        "qualified_human_review": None,
    }


def evaluate(corpus: Corpus, translator: TextTranslator) -> dict:
    """Evaluate only the authored turn text and explicit source direction."""
    rows = []
    excluded = []
    policy = SeverityPolicy()
    for scenario in corpus.scenarios:
        roles = {speaker.id: speaker.role for speaker in scenario.speakers}
        for turn in scenario.turns:
            identity = {"scenario_id": scenario.id, "turn_id": turn.id}
            if turn.event == "interruption":
                excluded.append({**identity, "reason": "capture_interruption"})
                continue
            target = OPPOSITE[turn.source_language]
            role = roles[turn.speaker_id]
            started = perf_counter()
            try:
                reply = translator.translate(turn.text, turn.source_language, "", "")
            except Exception:
                elapsed = (perf_counter() - started) * 1000
                reply = None
                # Provider exception details may contain input text or credentials.
                assessment = {"text": None, "rule_flags": [],
                              "review_reasons": ["translation_failed"]}
                raw_attempts = []
            else:
                elapsed = (perf_counter() - started) * 1000
                assessment = _assess(turn, reply, target, role, policy)
                raw_attempts = [
                    _assess(turn, attempt, target, role, policy) if attempt else None
                    for attempt in getattr(translator, "attempts", (reply,))
                ]
            available = reply is not None and bool(reply.text.strip()) and (
                "<unclear>" not in reply.text.casefold() and not reply.needs_clarification
            )
            rows.append({
                **identity,
                "speaker_role": role,
                "source": turn.text,
                "source_language": turn.source_language,
                "target_language": target,
                "direction": f"{turn.source_language}->{target}",
                "reference": turn.reference,
                "status": "candidate" if available else "unavailable",
                "translation_ms": elapsed,
                "attempts": raw_attempts,
                **assessment,
            })

    return {
        "total": _summarize(rows),
        "by_direction": {direction: _summarize([r for r in rows if r["direction"] == direction])
                         for direction in sorted({r["direction"] for r in rows})},
        "by_scenario": {scenario: _summarize([r for r in rows if r["scenario_id"] == scenario])
                        for scenario in sorted({r["scenario_id"] for r in rows})},
        "excluded": excluded,
        "turns": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, choices=("opus-mt", "deepseek", "both"))
    parser.add_argument("--models", type=Path, help="Local directories en-es/ and es-en/")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--allow-external", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")

    corpus_bytes = CORPUS.read_bytes()
    corpus = Corpus.model_validate_json(corpus_bytes)
    report = {
        "schema_version": 1,
        "scope": "fictional_text_only",
        "corpus_sha256": hashlib.sha256(corpus_bytes).hexdigest(),
        "host": {"platform": platform.system(), "architecture": platform.machine(),
                 "python": platform.python_version(), "logical_cpus": os.cpu_count()},
        "engines": {},
    }
    if args.engine in ("opus-mt", "both"):
        started = perf_counter()
        try:
            if args.models is None:
                raise FileNotFoundError
            local = OpusMT(args.models, args.threads)
        except FileNotFoundError:
            report["engines"]["opus-mt"] = {"status": "blocked", "reason": "model_files_missing"}
        except ModelChecksumMismatch:
            report["engines"]["opus-mt"] = {"status": "blocked", "reason": "model_checksum_mismatch"}
        except ImportError:
            report["engines"]["opus-mt"] = {"status": "blocked", "reason": "dependencies_missing"}
        except (ValueError, RuntimeError, OSError):
            report["engines"]["opus-mt"] = {"status": "blocked", "reason": "model_load_failed"}
        else:
            report["engines"]["opus-mt"] = {
                "status": "completed", "cpu_threads": args.threads,
                "model_load_ms": (perf_counter() - started) * 1000,
                "dependencies": local.dependencies,
                "checkpoints": local.checkpoints,
                **evaluate(corpus, local),
            }
    if args.engine in ("deepseek", "both"):
        if not args.allow_external:
            cloud = {"status": "blocked", "reason": "external_not_enabled"}
        elif not os.getenv("DEEPSEEK_API_KEY", "").strip():
            cloud = {"status": "blocked", "reason": "api_key_missing"}
        else:
            try:
                translator = ObservedDeepSeek()
            except (ImportError, ValueError, RuntimeError):
                cloud = {"status": "blocked", "reason": "provider_setup_failed"}
            else:
                cloud = {"status": "completed", "model": translator.model, **evaluate(corpus, translator)}
        report["engines"]["deepseek"] = cloud

    # Exclusive creation protects prior runs from accidental replacement.
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    for provider, run in report["engines"].items():
        print(f"{provider}: {run['status']}" + (f" ({run['reason']})" if "reason" in run else ""))
    return int(any(run["status"] != "completed" for run in report["engines"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
