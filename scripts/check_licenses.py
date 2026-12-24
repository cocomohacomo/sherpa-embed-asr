#!/usr/bin/env python3
"""Fail closed when a redistributable dependency is missing its license notice."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REQUIRED_LICENSES = (
    "sherpa-embed-asr.LICENSE.txt",
    "Apache-2.0.txt",
    "sherpa-onnx.LICENSE.txt",
    "onnxruntime.LICENSE.txt",
    "onnxruntime.ThirdPartyNotices.txt",
    "oed.LICENSE.txt",
    "kaldi-native-fbank.LICENSE.txt",
    "whisper-diarization-suite.NOTICE.txt",
    "audio-decoders.NOTICE.txt",
    "silero_vad.LICENSE.txt",
    "pyannote_segmentation3.LICENSE.txt",
    "3dspeaker.NOTICE.txt",
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--package", type=Path, help="Also validate a staged permissive distribution directory")
    args = parser.parse_args()
    root = args.root.resolve()
    errors: list[str] = []

    def require(path: Path, label: str) -> str:
        if not path.is_file():
            errors.append(f"missing {label}: {path}")
            return ""
        return path.read_text(encoding="utf-8", errors="replace")

    notices = require(root / "licenses/THIRD_PARTY_NOTICES.md", "third-party notice")
    model_licenses = require(root / "docs/MODEL_LICENSES.md", "model license inventory")
    cmake = require(root / "CMakeLists.txt", "CMake dependency declaration")
    for name in REQUIRED_LICENSES:
        require(root / "licenses" / name, "license/notice file")
        if name not in notices and name != "kaldi-native-fbank.LICENSE.txt":
            errors.append(f"{name} is not referenced by licenses/THIRD_PARTY_NOTICES.md")

    if "kaldi-native-fbank" not in notices or "kaldi-native-fbank.LICENSE.txt" not in notices:
        errors.append("optional kaldi-native-fbank dependency is absent from THIRD_PARTY_NOTICES.md")
    if "GIT_TAG v1.23.0" not in cmake or "kaldi-native-fbank" not in cmake:
        errors.append("CMake kaldi-native-fbank source revision is not pinned to v1.23.0")
    if "Apache-2.0" not in model_licenses or "CC BY-SA 4.0" not in model_licenses:
        errors.append("model license inventory is missing expected model/data license classes")

    # The Linux bench runtime (python-build-standalone) and its license texts move together.
    pbs_readme = require(root / "scripts/licenses/python-build-standalone/README.txt",
                         "python-build-standalone license set")
    pack_sh = require(root / "scripts/pack_distro.sh", "Linux pack script")
    pinned = re.search(r"releases/download/(\d+)/cpython-([0-9.]+)\+", pack_sh)
    if pinned and pbs_readme and f"cpython-{pinned.group(2)}+{pinned.group(1)}" not in pbs_readme:
        errors.append(f"scripts/licenses/python-build-standalone/ is not for the runtime pack_distro.sh pins "
                      f"(cpython-{pinned.group(2)}+{pinned.group(1)})")

    if args.package:
        package = args.package.resolve()
        package_required = (
            "sherpa-embed-asr.LICENSE.txt", "Apache-2.0.txt",
            "sherpa-onnx.LICENSE.txt", "onnxruntime.LICENSE.txt",
            "onnxruntime.ThirdPartyNotices.txt", "oed.LICENSE.txt",
            "kaldi-native-fbank.LICENSE.txt", "audio-decoders.NOTICE.txt",
            "silero_vad.LICENSE.txt", "pyannote_segmentation3.LICENSE.txt",
            "3dspeaker.NOTICE.txt",
            "whisper-diarization-suite.NOTICE.txt",
            "punct_ja_conv.NOTICE.txt",  # CC BY-SA 4.0: credit, license and changes
        )
        for name in package_required:
            if not (package / "licenses" / name).is_file():
                errors.append(f"staged package is missing licenses/{name}")
        forbidden_assets = (
            "configs/punct_ja_cv.tsv",
            "configs/seibunka_ngram.bin", "configs/seibunka_keep.tsv",
            "configs/seibunka_ranker.bin", "models/seibunka/kana_kanji.tsv",
        )
        for name in forbidden_assets:
            if (package / name).exists():
                errors.append(f"default package contains restricted asset: {name}")
        config_path = package / "configs/asr_default.json"
        if config_path.is_file():
            import json
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if config.get("punctuation", "model") == "model":  # the schema's default
                for key, name in (("punct_model_path", "configs/punct_ja_conv.bin"),
                                  ("punct_nn_model_path", "configs/punct_ja_gru.bin")):
                    name = config.get(key, name)
                    if not name or not (package / name).is_file():
                        errors.append(f"punctuation model {key}={name!r} is not in the package")
            if config.get("seibunka", {}).get("enabled") is not False:
                errors.append("default package must disable seibunka")
        else:
            errors.append("default package is missing configs/asr_default.json")
        if not (package / "LICENSE").is_file():
            errors.append("staged package is missing root LICENSE")
        if not (package / "licenses/THIRD_PARTY_NOTICES.md").is_file():
            errors.append("staged package is missing THIRD_PARTY_NOTICES.md")

    if errors:
        print("LICENSE AUDIT: FAIL", file=sys.stderr)
        for error in errors:
            print(f" - {error}", file=sys.stderr)
        return 1
    print(f"LICENSE AUDIT: PASS ({len(REQUIRED_LICENSES)} source license/notice files; default package profile enforced when staged)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
