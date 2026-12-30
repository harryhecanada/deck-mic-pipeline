from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import urllib.error
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

VALID_LABELS = ("wake", "hard_neg", "neg", "ambiguous")
DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash-1214"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def load_classified_filenames(labels_path: Path) -> set[str]:
    classified: set[str] = set()
    if not labels_path.exists():
        return classified
    with labels_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            wav_name = rec.get("wav") or rec.get("filename")
            if isinstance(wav_name, str):
                classified.add(wav_name)
    return classified


def load_sidecar(wav_path: Path) -> dict[str, Any]:
    sidecar_path = wav_path.with_suffix(".json")
    if not sidecar_path.exists():
        return {}
    try:
        return json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def transcribe_faster_whisper(wav_path: Path) -> str:
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed. Install it with `pip install faster-whisper` "
            "or run with `--asr none`."
        ) from exc

    model = _get_whisper_model(WhisperModel)
    try:
        import soundfile as sf  # type: ignore

        audio, _sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        segments, _info = model.transcribe(mono, beam_size=1, vad_filter=True)
    except ImportError:
        segments, _info = model.transcribe(str(wav_path), beam_size=1, vad_filter=True)
    return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()


_WHISPER_CACHE: dict[str, Any] = {}


def _get_whisper_model(model_cls: Any) -> Any:
    if "model" not in _WHISPER_CACHE:
        model_name = os.environ.get("WHISPER_MODEL", "base.en")
        _WHISPER_CACHE["model"] = model_cls(model_name, compute_type="int8")
    return _WHISPER_CACHE["model"]


def _best_similarity(norm_transcript: str, norm_wake: str) -> float:
    if not norm_transcript or not norm_wake:
        return 0.0
    best = SequenceMatcher(None, norm_transcript, norm_wake).ratio()
    t_words = norm_transcript.split()
    w_len = len(norm_wake.split())
    if len(t_words) > w_len:
        for i in range(len(t_words) - w_len + 1):
            window = " ".join(t_words[i : i + w_len])
            best = max(best, SequenceMatcher(None, window, norm_wake).ratio())
    return best


def _split_wake_aliases(wake_phrase: str) -> list[str]:
    aliases = [normalize_text(p) for p in re.split(r"[,，|]", wake_phrase) if p.strip()]
    return [a for a in aliases if a]


def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def classify_heuristic(transcript: str, wake_phrase: str) -> dict[str, Any]:
    norm_t = normalize_text(transcript)
    aliases = _split_wake_aliases(wake_phrase)
    if not norm_t:
        return {"label": "neg", "confidence": 0.5, "reason": "empty_transcript"}

    for norm_w in aliases:
        if norm_t == norm_w or f" {norm_w} " in f" {norm_t} " or (_has_cjk(norm_w) and norm_w in norm_t):
            return {"label": "wake", "confidence": 0.95, "reason": f"wake_phrase_match:{norm_w}"}

    best_ratio = 0.0
    best_alias = ""
    for norm_w in aliases:
        ratio = _best_similarity(norm_t, norm_w)
        if ratio > best_ratio:
            best_ratio = ratio
            best_alias = norm_w

    if best_ratio >= 0.55:
        return {
            "label": "hard_neg",
            "confidence": round(min(0.95, 0.5 + best_ratio * 0.45), 3),
            "reason": f"similar_to_wake_phrase:{best_alias}:{best_ratio:.2f}",
        }
    if best_ratio >= 0.45:
        return {
            "label": "ambiguous",
            "confidence": round(best_ratio, 3),
            "reason": f"partial_similarity:{best_alias}:{best_ratio:.2f}",
        }
    return {"label": "neg", "confidence": 0.85, "reason": "no_wake_match"}


def _parse_classifier_json(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    data = json.loads(text)
    label = data.get("label")
    if label not in VALID_LABELS:
        raise ValueError(f"invalid classifier label: {label!r} (expected one of {VALID_LABELS})")
    confidence = float(data.get("confidence", 0.5))
    reason = str(data.get("reason", ""))
    return {"label": label, "confidence": confidence, "reason": reason}


def classify_openrouter(
    transcript: str,
    metadata: dict[str, Any],
    wake_phrase: str,
    model: str,
) -> dict[str, Any]:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set in the environment")

    audio_meta = {
        "duration_secs": metadata.get("duration_secs"),
        "rms_left_dbfs": metadata.get("rms_left_dbfs"),
        "rms_right_dbfs": metadata.get("rms_right_dbfs"),
        "azimuth_deg": metadata.get("azimuth_deg"),
    }
    prompt = (
        f"Classify this captured utterance for a wake-word detector whose wake phrase is {wake_phrase!r}.\n"
        f"Valid labels: wake, hard_neg, neg, ambiguous.\n"
        f"- wake: clearly contains the wake phrase.\n"
        f"- hard_neg: sounds similar or is confusable with the wake phrase, but is not it.\n"
        f"- neg: unrelated speech, background audio, or silence.\n"
        f"- ambiguous: unclear or borderline.\n"
        f"Transcript: {transcript!r}\n"
        f"Audio metadata: {json.dumps(audio_meta)}\n"
        f'Respond ONLY with strict JSON: {{"label": "...", "confidence": 0.0, "reason": "..."}}'
    )

    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        OPENROUTER_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"OpenRouter API request failed with HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"OpenRouter API request failed: {exc.reason}") from exc

    content = payload["choices"][0]["message"]["content"]
    return _parse_classifier_json(content)


def classify_cli(
    cmd: str,
    transcript: str,
    metadata: dict[str, Any],
    wake_phrase: str,
    wav_path: Path,
) -> dict[str, Any]:
    if not cmd:
        raise ValueError("--classifier-cmd is required when --classifier cli is selected")
    payload = json.dumps(
        {
            "wav": wav_path.name,
            "wav_path": str(wav_path),
            "wake_phrase": wake_phrase,
            "transcript": transcript,
            "metadata": metadata,
        }
    )
    proc = subprocess.run(
        shlex.split(cmd),
        input=payload,
        text=True,
        capture_output=True,
        check=True,
    )
    return _parse_classifier_json(proc.stdout)


def run_classifier(args: argparse.Namespace) -> dict[str, int]:
    inbox: Path = args.inbox
    dataset_dir: Path = args.dataset_dir
    labels_path = dataset_dir / "labels.jsonl"
    already_classified = load_classified_filenames(labels_path)

    wavs = sorted(inbox.glob("*.wav"))
    counts = {"processed": 0, "skipped": 0, "wake": 0, "hard_neg": 0, "neg": 0, "ambiguous": 0}

    if not args.dry_run:
        dataset_dir.mkdir(parents=True, exist_ok=True)
        for label in VALID_LABELS:
            (dataset_dir / label).mkdir(parents=True, exist_ok=True)

    for wav_path in wavs:
        if wav_path.name in already_classified:
            counts["skipped"] += 1
            continue

        sidecar = load_sidecar(wav_path)
        if args.asr == "faster-whisper":
            transcript = transcribe_faster_whisper(wav_path)
            if not transcript.strip():
                result = {"label": "neg", "confidence": 0.9, "reason": "no_speech"}
            else:
                result = _dispatch_stage2(args, transcript, sidecar, wav_path)
        else:
            transcript = str(sidecar.get("transcript", ""))
            result = _dispatch_stage2(args, transcript, sidecar, wav_path)

        label = result["label"]
        record = {
            "wav": wav_path.name,
            "label": label,
            "confidence": result["confidence"],
            "reason": result["reason"],
            "transcript": transcript,
            "classifier": args.classifier,
            "asr": args.asr,
            "metadata": {
                k: sidecar[k]
                for k in ("timestamp_ms", "duration_secs", "rms_left_dbfs", "rms_right_dbfs", "azimuth_deg")
                if k in sidecar
            },
        }

        dest = dataset_dir / label / wav_path.name
        if not args.dry_run:
            if args.move:
                shutil.move(str(wav_path), str(dest))
            else:
                shutil.copy2(str(wav_path), str(dest))
            with labels_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

        counts["processed"] += 1
        counts[label] += 1
        print(json.dumps(record))

    return counts


def _dispatch_stage2(
    args: argparse.Namespace,
    transcript: str,
    metadata: dict[str, Any],
    wav_path: Path,
) -> dict[str, Any]:
    if args.classifier == "heuristic":
        return classify_heuristic(transcript, args.wake_phrase)
    if args.classifier == "openrouter":
        return classify_openrouter(transcript, metadata, args.wake_phrase, args.model)
    if args.classifier == "cli":
        return classify_cli(args.classifier_cmd, transcript, metadata, args.wake_phrase, wav_path)
    raise ValueError(f"unsupported classifier: {args.classifier}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Two-stage classifier for captured stereo wake-training clips"
    )
    parser.add_argument("--inbox", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--wake-phrase", type=str, default="hey deck")
    parser.add_argument("--asr", choices=("none", "faster-whisper"), default="none")
    parser.add_argument("--classifier", choices=("heuristic", "openrouter", "cli"), default="heuristic")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--classifier-cmd", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    transfer = parser.add_mutually_exclusive_group()
    transfer.add_argument("--copy", action="store_true", default=True, help="Copy WAVs into dataset-dir (default)")
    transfer.add_argument("--move", action="store_true", default=False, help="Move WAVs instead of copying")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    counts = run_classifier(args)
    print(json.dumps({"summary": counts}))


if __name__ == "__main__":
    main()
