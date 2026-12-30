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


def extract_timestamp_ms(name_or_path: str | Path, metadata: dict[str, Any] | None = None) -> float | None:
    """Extract capture timestamp in ms from metadata dict or filename `utt_<ms>_<seq>.wav`."""
    if metadata:
        raw_ts = metadata.get("timestamp_ms")
        if isinstance(raw_ts, (int, float)):
            return float(raw_ts)
        nested = metadata.get("metadata")
        if isinstance(nested, dict) and isinstance(nested.get("timestamp_ms"), (int, float)):
            return float(nested["timestamp_ms"])
    name = Path(name_or_path).name
    m = re.search(r"utt_(\d+(?:\.\d+)?)_\d+", name)
    if m:
        return float(m.group(1))
    m_alt = re.search(r"(\d{10,16})", name)
    if m_alt:
        return float(m_alt.group(1))
    return None


def transcribe_faster_whisper(wav_path: Path) -> tuple[str, list[dict[str, Any]]]:
    """Transcribe audio with faster-whisper, returning `(transcript, words)` with timestamps."""
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed. Install it with `pip install faster-whisper` "
            "or run with `--asr none`."
        ) from exc

    model = _get_whisper_model(WhisperModel)
    audio_input: Any = str(wav_path)
    try:
        import soundfile as sf  # type: ignore

        audio, _sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        audio_input = audio.mean(axis=1)
    except ImportError:
        pass

    try:
        segments, _info = model.transcribe(
            audio_input, beam_size=1, vad_filter=True, word_timestamps=True
        )
    except TypeError:
        segments, _info = model.transcribe(audio_input, beam_size=1, vad_filter=True)

    texts: list[str] = []
    words: list[dict[str, Any]] = []
    for seg in segments:
        seg_text = getattr(seg, "text", "")
        if seg_text and seg_text.strip():
            texts.append(seg_text.strip())
        seg_words = getattr(seg, "words", None)
        if seg_words:
            for w in seg_words:
                w_text = str(getattr(w, "word", "")).strip()
                if not w_text:
                    continue
                words.append(
                    {
                        "word": w_text,
                        "start": float(getattr(w, "start", 0.0)),
                        "end": float(getattr(w, "end", 0.0)),
                    }
                )
    return " ".join(texts).strip(), words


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


_CJK_FALLBACK_PINYIN: dict[str, str] = {
    "花": "hua",
    "画": "hua",
    "华": "hua",
    "化": "hua",
    "划": "hua",
    "哗": "hua",
    "话": "hua",
    "桦": "hua",
    "滑": "hua",
    "骅": "hua",
    "哈": "ha",
    "呵": "he",
    "发": "fa",
    "法": "fa",
    "放": "fang",
    "说": "shuo",
    "电": "dian",
}


def _to_pinyin_tokens(text: str) -> list[str]:
    """Convert CJK/mixed text into lowercase tone-less pinyin tokens.

    Uses `pypinyin` when installed, falling back to `_CJK_FALLBACK_PINYIN`.
    """
    cleaned = text.strip()
    if not cleaned:
        return []
    try:
        from pypinyin import Style, lazy_pinyin  # type: ignore

        raw = lazy_pinyin(cleaned, style=Style.NORMAL, errors="ignore")
        tokens = [re.sub(r"[^a-z0-9]", "", tok.lower()) for tok in raw]
        return [tok for tok in tokens if tok]
    except ImportError:
        tokens = []
        buf = ""
        for ch in cleaned:
            if "\u4e00" <= ch <= "\u9fff":
                if buf:
                    tokens.extend(t for t in normalize_text(buf).split() if t)
                    buf = ""
                tokens.append(_CJK_FALLBACK_PINYIN.get(ch, ch))
            else:
                buf += ch
        if buf:
            tokens.extend(t for t in normalize_text(buf).split() if t)
        return tokens


def _pinyin_similarity(t_tokens: list[str], w_tokens: list[str]) -> tuple[bool, float]:
    """Return `(exact_subsequence_match, best_window_ratio)` on pinyin token lists."""
    if not t_tokens or not w_tokens:
        return False, 0.0
    t_joined = "".join(t_tokens)
    w_joined = "".join(w_tokens)
    if w_joined and w_joined in t_joined:
        return True, 1.0
    best = SequenceMatcher(None, t_joined, w_joined).ratio()
    w_len = len(w_tokens)
    if len(t_tokens) > w_len:
        for i in range(len(t_tokens) - w_len + 1):
            win = "".join(t_tokens[i : i + w_len])
            best = max(best, SequenceMatcher(None, win, w_joined).ratio())
    # Account for partial syllable overlap (e.g. "说话" [shuo, hua] vs "画画" [hua, hua])
    remaining = list(t_tokens)
    matched = 0
    for tok in w_tokens:
        if tok in remaining:
            remaining.remove(tok)
            matched += 1
    if matched > 0:
        best = max(best, matched / float(len(w_tokens)))
    return False, best


def find_wake_t_end(words: list[dict[str, Any]], wake_phrase: str) -> float | None:
    """Locate end timestamp (seconds) of the wake word/phrase inside ASR word list."""
    if not words:
        return None
    aliases = _split_wake_aliases(wake_phrase)
    if not aliases:
        return None

    norm_words = [normalize_text(str(w.get("word", ""))) for w in words]
    for alias in aliases:
        alias_no_space = alias.replace(" ", "")
        # Sliding span match over word tokens (handles both spaced English and CJK chars)
        for i in range(len(words)):
            joined = ""
            for j in range(i, min(len(words), i + 6)):
                joined += norm_words[j].replace(" ", "")
                if not joined:
                    continue
                if alias_no_space == joined or (alias_no_space and alias_no_space in joined):
                    end_val = words[j].get("end")
                    if isinstance(end_val, (int, float)):
                        return round(float(end_val), 3)

    # Phonetic fallback when exact text match fails
    for alias in aliases:
        if not _has_cjk(alias):
            continue
        w_py = "".join(_to_pinyin_tokens(alias))
        if not w_py:
            continue
        for i in range(len(words)):
            joined_py = ""
            for j in range(i, min(len(words), i + 6)):
                joined_py += "".join(_to_pinyin_tokens(str(words[j].get("word", ""))))
                if w_py and w_py in joined_py:
                    end_val = words[j].get("end")
                    if isinstance(end_val, (int, float)):
                        return round(float(end_val), 3)
    return None


def apply_quarantine_mask(
    records: list[dict[str, Any]],
    window_ms: float = 2000.0,
) -> list[dict[str, Any]]:
    """Mark any non-`wake` record within `±window_ms` of an `ambiguous` record as quarantined.

    Mutates and returns `records`. `wake` records are never quarantined.
    """
    ambiguous_ts: list[float] = []
    for rec in records:
        if rec.get("label") != "ambiguous":
            continue
        wav_name = str(rec.get("wav") or rec.get("filename") or "")
        ts = extract_timestamp_ms(wav_name, rec)
        if ts is not None:
            ambiguous_ts.append(ts)

    for rec in records:
        if rec.get("label") == "wake":
            rec["quarantined"] = False
            continue
        wav_name = str(rec.get("wav") or rec.get("filename") or "")
        ts = extract_timestamp_ms(wav_name, rec)
        if ts is not None and ambiguous_ts and any(abs(ts - a_ts) <= window_ms for a_ts in ambiguous_ts):
            rec["quarantined"] = True
        else:
            rec["quarantined"] = False
    return records


def classify_heuristic(transcript: str, wake_phrase: str) -> dict[str, Any]:
    norm_t = normalize_text(transcript)
    aliases = _split_wake_aliases(wake_phrase)
    if not norm_t:
        return {"label": "neg", "confidence": 0.5, "reason": "empty_transcript"}

    for norm_w in aliases:
        if norm_t == norm_w or f" {norm_w} " in f" {norm_t} " or (_has_cjk(norm_w) and norm_w in norm_t):
            return {"label": "wake", "confidence": 0.95, "reason": f"wake_phrase_match:{norm_w}"}

    # CJK phonetic / homophone matching (pypinyin if installed, else built-in map)
    has_cjk_alias = any(_has_cjk(a) for a in aliases)
    if has_cjk_alias or _has_cjk(norm_t):
        t_py = _to_pinyin_tokens(norm_t)
        best_py_ratio = 0.0
        best_py_alias = ""
        for norm_w in aliases:
            w_py = _to_pinyin_tokens(norm_w)
            exact_py, py_ratio = _pinyin_similarity(t_py, w_py)
            if exact_py and (len("".join(w_py)) >= 2):
                return {
                    "label": "ambiguous",
                    "confidence": 0.75,
                    "reason": f"cjk_homophone_match:{norm_w}:{''.join(w_py)}",
                }
            if py_ratio > best_py_ratio:
                best_py_ratio = py_ratio
                best_py_alias = norm_w
        if best_py_ratio >= 0.50:
            return {
                "label": "hard_neg",
                "confidence": round(min(0.90, 0.50 + best_py_ratio * 0.40), 3),
                "reason": f"cjk_phonetic_near_miss:{best_py_alias}:{best_py_ratio:.2f}",
            }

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


def _load_all_records(labels_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not labels_path.exists():
        return records
    with labels_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def _write_all_records(labels_path: Path, records: list[dict[str, Any]]) -> None:
    tmp_path = labels_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_path.replace(labels_path)


def run_classifier(args: argparse.Namespace) -> dict[str, int]:
    inbox: Path = args.inbox
    dataset_dir: Path = args.dataset_dir
    labels_path = dataset_dir / "labels.jsonl"
    already_classified = load_classified_filenames(labels_path)
    existing_records = _load_all_records(labels_path)

    wavs = sorted(inbox.glob("*.wav"))
    counts = {"processed": 0, "skipped": 0, "wake": 0, "hard_neg": 0, "neg": 0, "ambiguous": 0}
    new_records: list[dict[str, Any]] = []

    if not args.dry_run:
        dataset_dir.mkdir(parents=True, exist_ok=True)
        for label in VALID_LABELS:
            (dataset_dir / label).mkdir(parents=True, exist_ok=True)

    for wav_path in wavs:
        if wav_path.name in already_classified:
            counts["skipped"] += 1
            continue

        sidecar = load_sidecar(wav_path)
        words: list[dict[str, Any]] = []
        if args.asr == "faster-whisper":
            transcript, words = transcribe_faster_whisper(wav_path)
            if not transcript.strip():
                result = {"label": "neg", "confidence": 0.9, "reason": "no_speech"}
            else:
                result = _dispatch_stage2(args, transcript, sidecar, wav_path)
        else:
            transcript = str(sidecar.get("transcript", ""))
            result = _dispatch_stage2(args, transcript, sidecar, wav_path)

        label = result["label"]
        t_end: float | None = None
        if label == "wake" and words:
            t_end = find_wake_t_end(words, args.wake_phrase)
        elif label == "wake" and isinstance(sidecar.get("t_end"), (int, float)):
            t_end = float(sidecar["t_end"])

        metadata = {
            k: sidecar[k]
            for k in ("timestamp_ms", "duration_secs", "rms_left_dbfs", "rms_right_dbfs", "azimuth_deg")
            if k in sidecar
        }
        if "timestamp_ms" not in metadata:
            ts = extract_timestamp_ms(wav_path.name)
            if ts is not None:
                metadata["timestamp_ms"] = ts

        record = {
            "wav": wav_path.name,
            "label": label,
            "confidence": result["confidence"],
            "reason": result["reason"],
            "transcript": transcript,
            "t_end": t_end,
            "classifier": args.classifier,
            "asr": args.asr,
            "metadata": metadata,
        }

        dest = dataset_dir / label / wav_path.name
        if not args.dry_run:
            if args.move:
                shutil.move(str(wav_path), str(dest))
            else:
                shutil.copy2(str(wav_path), str(dest))
        new_records.append(record)

        counts["processed"] += 1
        counts[label] += 1
        print(json.dumps(record, ensure_ascii=False))

    if not args.dry_run and (new_records or existing_records):
        all_records = existing_records + new_records
        apply_quarantine_mask(all_records, window_ms=2000.0)
        _write_all_records(labels_path, all_records)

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
