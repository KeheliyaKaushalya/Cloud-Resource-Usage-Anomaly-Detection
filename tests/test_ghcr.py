"""Offline checks for image naming and release workflow guardrails."""
from pathlib import Path
import unittest

from scripts.ghcr_image import digest_ref, image_name, image_ref

ROOT = Path(__file__).resolve().parents[1]
REPO = "ExampleOwner/Cloud-Resource-Usage-Anomaly-Detection"
IMAGE = "ghcr.io/exampleowner/cloud-resource-usage-anomaly-detection"
FLOW = (ROOT / ".github/workflows/ghcr.yml").read_text(encoding="utf-8")
VERIFY, PUBLISH = FLOW.split("\n  publish:\n", 1)


class RegistryTests(unittest.TestCase):
    def test_lowercase_owner_and_repo(self):
        self.assertEqual(image_name(REPO), IMAGE)

    def test_revision_reference(self):
        self.assertEqual(image_ref(REPO, "a" * 40), IMAGE + ":sha-" + "a" * 40)

    def test_digest_reference(self):
        digest = "sha256:" + "9" * 64
        self.assertEqual(digest_ref(REPO, digest), IMAGE + "@" + digest)

    def test_reject_invalid_owner_and_repo(self):
        for value in ["owner", "owner/a/b", "owner/repo:latest", "/a", "owner/..", "a/b\n"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                image_name(value)

    def test_reject_bad_revision(self):
        for value in ["latest", "1234567", "x" * 40, "0" * 41]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                image_ref(REPO, value)

    def test_reject_incomplete_digest(self):
        with self.assertRaises(ValueError):
            digest_ref(REPO, "sha256:abcd")

    def test_verify_has_no_package_write(self):
        self.assertNotIn("packages: write", VERIFY)
        self.assertNotIn("docker login", VERIFY)
        self.assertNotIn("pull_request_target", FLOW)
        self.assertIn("default: false", VERIFY)

    def test_publish_requires_main_and_opt_in(self):
        for guard in ["needs: verify", "github.ref == 'refs/heads/main'",
                      "github.event_name == 'workflow_dispatch' && inputs.publish",
                      "github.event_name == 'push' && vars.GHCR_AUTO_PUBLISH == 'true'",
                      "packages: write"]:
            self.assertIn(guard, PUBLISH)

    def test_tested_image_is_reused(self):
        self.assertIn("--no-build --pull never", VERIFY)
        self.assertIn("scripts.docker_smoke", VERIFY)
        self.assertIn("docker image save", VERIFY)
        self.assertNotIn("docker build", PUBLISH)
        self.assertLess(PUBLISH.index("docker load"), PUBLISH.index("docker login"))
        self.assertIn('docker pull "$pinned"', PUBLISH)

    def test_both_services_use_the_selected_image(self):
        overlay = (ROOT / "docker/docker-compose.ghcr.yml").read_text(encoding="utf-8")
        self.assertEqual(overlay.count("image: "), 2)
        self.assertEqual(overlay.count("${CLOUD_APP_IMAGE:?"), 2)
