from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .classify import VALID_LABELS, apply_quarantine_mask

DEFAULT_PLAYERS = ("ffplay", "mpv", "aplay")


def detect_audio_player(preferred: str | None = None) -> str | None:
    if preferred:
        return shutil.which(preferred) or preferred
    for name in DEFAULT_PLAYERS:
        found = shutil.which(name)
        if found:
            return found
    return None


def play_wav(wav_path: Path, player: str | None = None) -> None:
    exe = detect_audio_player(player)
    if exe is None:
        print(f"[warn] no audio player found (tried {', '.join(DEFAULT_PLAYERS)}); skipping playback")
        return
    base = Path(exe).name
    if base == "ffplay":
        cmd = [exe, "-nodisp", "-autoexit", "-loglevel", "quiet", str(wav_path)]
    elif base == "mpv":
        cmd = [exe, "--no-video", "--really-quiet", str(wav_path)]
    else:
        cmd = [exe, str(wav_path)]
    subprocess.run(cmd, check=False)


def load_labels(labels_path: Path) -> list[dict[str, Any]]:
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


def save_labels(labels_path: Path, records: list[dict[str, Any]]) -> None:
    tmp_path = labels_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_path.replace(labels_path)


def _locate_wav(dataset_dir: Path, rec: dict[str, Any]) -> Path | None:
    wav_name = rec.get("wav") or rec.get("filename")
    if not isinstance(wav_name, str):
        return None
    label = rec.get("label")
    if isinstance(label, str):
        candidate = dataset_dir / label / wav_name
        if candidate.exists():
            return candidate
    for folder in VALID_LABELS:
        candidate = dataset_dir / folder / wav_name
        if candidate.exists():
            return candidate
    return None


def audit_dataset(
    dataset_dir: Path,
    target_labels: set[str] | None = None,
    no_play: bool = False,
    player: str | None = None,
    include_audited: bool = False,
    input_fn: Callable[[str], str] = input,
    play_fn: Callable[[Path], None] | None = None,
) -> dict[str, int]:
    labels_path = dataset_dir / "labels.jsonl"
    records = load_labels(labels_path)
    targets = target_labels or {"ambiguous"}

    stats = {"reviewed": 0, "wake": 0, "neg": 0, "hard_neg": 0, "skipped": 0, "quit": 0}
    key_map = {"y": "wake", "n": "neg", "h": "hard_neg"}
    changed = False

    for rec in records:
        if rec.get("label") not in targets:
            continue
        if not include_audited and rec.get("audited") is True:
            continue

        wav_name = str(rec.get("wav") or rec.get("filename") or "")
        wav_path = _locate_wav(dataset_dir, rec)
        transcript = rec.get("transcript", "")
        reason = rec.get("reason", "")
        print(
            f"\n[{rec.get('label')}] {wav_name} | transcript={transcript!r} | reason={reason}"
        )

        if not no_play and wav_path is not None:
            if play_fn is not None:
                play_fn(wav_path)
            else:
                play_wav(wav_path, player=player)

        while True:
            choice = input_fn("Label [y=wake, n=neg, h=hard_neg, s=skip, q=quit]: ").strip().lower()
            if choice in ("y", "n", "h", "s", "q"):
                break
            print("Invalid input. Enter one of: y, n, h, s, q")

        if choice == "q":
            stats["quit"] = 1
            break
        if choice == "s":
            stats["skipped"] += 1
            continue

        new_label = key_map[choice]
        old_label = rec.get("label")
        rec["label"] = new_label
        rec["audited"] = True
        changed = True
        stats["reviewed"] += 1
        stats[new_label] += 1

        if wav_path is not None and old_label != new_label:
            dest_dir = dataset_dir / new_label
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(wav_path), str(dest_dir / wav_name))

    if changed:
        apply_quarantine_mask(records)
        save_labels(labels_path, records)

    return stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Interactive terminal audit CLI for wake-word dataset")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument(
        "--labels",
        type=str,
        default="ambiguous",
        help="Comma-separated labels to review (default: ambiguous; e.g. ambiguous,wake)",
    )
    parser.add_argument("--no-play", action="store_true", help="Do not play audio clips")
    parser.add_argument("--player", type=str, default=None, help="Audio player binary (ffplay/mpv/aplay)")
    parser.add_argument("--include-audited", action="store_true", help="Re-review already audited clips")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    targets = {item.strip() for item in args.labels.split(",") if item.strip()}
    stats = audit_dataset(
        dataset_dir=args.dataset_dir,
        target_labels=targets,
        no_play=args.no_play,
        player=args.player,
        include_audited=args.include_audited,
    )
    print(json.dumps({"summary": stats}))


if __name__ == "__main__":
    main()
