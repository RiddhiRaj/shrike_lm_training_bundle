from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from shrike_tasks.release import sha256_file, validate_release_manifest


class ReleaseTests(unittest.TestCase):
    def test_manifest_validation_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifact = root / "artifact.bin"
            artifact.write_bytes(b"shrike")
            manifest = root / "release.manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "artifacts": [
                            {
                                "path": artifact.name,
                                "bytes": artifact.stat().st_size,
                                "sha256": sha256_file(artifact),
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(validate_release_manifest(manifest), [])
            artifact.write_bytes(b"changed")
            self.assertTrue(validate_release_manifest(manifest))


if __name__ == "__main__":
    unittest.main()
