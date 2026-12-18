"""Replay the Greatest Hits timing calibration. Use --sources for offline recordings."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from urllib.request import urlopen


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources", type=Path, help="Folder containing both source MP4s named in the receipt"
    )
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("recorded-impact-sync.json").read_text())
    scorer = Path(__file__).resolve().parents[2] / "scripts" / "media" / "ltx_av_sync.py"
    period = 1 / Fraction(manifest["fps"])
    output = []
    with tempfile.TemporaryDirectory(prefix="poros-impacts-") as temp:
        work = Path(temp)
        sources = {}
        for name, src in manifest["sources"].items():
            if args.sources is not None:
                path = args.sources / src["filename"]
            else:
                path = work / src["filename"]
                with urlopen(src["url"], timeout=60) as response:
                    path.write_bytes(response.read(8 * 1024 * 1024 + 1))
            if hashlib.sha256(path.read_bytes()).hexdigest() != src["sha256"]:
                raise ValueError(f"Wrong source content: {path.name}")
            sources[name] = path
        for event in manifest["events"]:
            start, end = event["start_frame"], event["end_frame_exclusive"]
            base = work / "window.mkv"
            filters = (
                f"[0:v]trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS[v];"
                f"[0:a]atrim=start={float(start * period):.9f}:end={float(end * period):.9f},"
                "asetpts=PTS-STARTPTS[a]"
            )
            ffmpeg(
                "-i",
                sources[event["source"]],
                "-filter_complex_threads",
                1,
                "-filter_complex",
                filters,
                "-map",
                "[v]",
                "-map",
                "[a]",
                "-threads",
                1,
                "-c:v",
                "ffv1",
                "-c:a",
                "pcm_f32le",
                base,
            )
            for expected in event["results"]:
                delta = expected["injected_offset_ms"]
                clip = base
                if delta:
                    clip = work / "shift.mkv"
                    ffmpeg(
                        "-i",
                        base,
                        "-itsoffset",
                        abs(delta) / 1000,
                        "-i",
                        base,
                        "-map",
                        "0:v" if delta > 0 else "1:v",
                        "-map",
                        "1:a" if delta > 0 else "0:a",
                        "-c",
                        "copy",
                        clip,
                    )
                result = subprocess.run(
                    [
                        sys.executable,
                        str(scorer),
                        str(clip),
                        "--contact-frame",
                        str(event["contact_frame"] - start),
                        "--max-offset-ms",
                        str(manifest["max_offset_ms"]),
                    ],
                    capture_output=True,
                    text=True,
                )
                if result.returncode not in (0, 1):
                    raise RuntimeError(result.stderr)
                measured = json.loads(result.stdout)
                reproduced = (
                    measured["passed"] == expected["passed"]
                    and "offset_ms" in measured
                    and abs(measured["offset_ms"] - expected["offset_ms"]) <= 2
                )
                output.append(
                    {
                        "source": event["source"],
                        "contact_frame": event["contact_frame"],
                        "injected_offset_ms": delta,
                        "offset_ms": measured.get("offset_ms"),
                        "passed": measured["passed"],
                        "reproduced": reproduced,
                    }
                )
    print(json.dumps(output, indent=2, allow_nan=False))
    return int(not all(row["reproduced"] for row in output))


if __name__ == "__main__":
    raise SystemExit(main())
