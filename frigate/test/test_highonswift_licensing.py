"""Tests for the HighOnSwift commercial licensing guard."""

import os
import unittest
from typing import Any
from unittest.mock import patch

from pydantic import ValidationError

from frigate.config import FrigateConfig
from frigate.config.config import DEFAULT_CONFIG


class TestCommercialLicensing(unittest.TestCase):
    def setUp(self) -> None:
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("PLUS_API_KEY", None)

    def _config(self, **sections: Any) -> dict[str, Any]:
        return {"mqtt": {"enabled": False}, "cameras": {}, **sections}

    def _assert_rejected(self, message: str, **sections: Any) -> None:
        with self.assertRaisesRegex(ValidationError, message):
            FrigateConfig.parse_object(self._config(**sections))

    def test_new_config_has_restricted_features_disabled(self) -> None:
        config = FrigateConfig.parse_yaml(DEFAULT_CONFIG)

        self.assertTrue(config.highonswift_strict_commercial)
        self.assertFalse(config.semantic_search.enabled)
        self.assertFalse(config.face_recognition.enabled)
        self.assertEqual(config.genai, {})
        self.assertFalse(config.objects.genai.enabled)
        self.assertFalse(config.review.genai.enabled)
        self.assertFalse(config.plus_api.is_active())

    def test_jina_semantic_search_is_rejected(self) -> None:
        for model in ("jinav1", "jinav2", "jina", None):
            with self.subTest(model=model):
                self._assert_rejected(
                    "Jina models are not allowed",
                    semantic_search={"enabled": True, "model": model},
                )

    def test_semantic_search_with_default_model_is_rejected(self) -> None:
        self._assert_rejected(
            "Jina models are not allowed", semantic_search={"enabled": True}
        )

    def test_disabled_jina_semantic_search_is_accepted(self) -> None:
        config = FrigateConfig.parse_object(
            self._config(semantic_search={"enabled": False, "model": "jinav2"})
        )

        self.assertFalse(config.semantic_search.enabled)

    def test_face_recognition_is_rejected(self) -> None:
        self._assert_rejected(
            "face_recognition is not allowed", face_recognition={"enabled": True}
        )

    def test_plus_api_key_in_environment_is_rejected(self) -> None:
        os.environ["PLUS_API_KEY"] = "test-key"

        self._assert_rejected("Frigate\\+ is not allowed")

    def test_plus_api_key_in_environment_vars_is_rejected(self) -> None:
        self._assert_rejected(
            "Frigate\\+ is not allowed",
            environment_vars={"PLUS_API_KEY": "test-key"},
        )

    def test_plus_model_is_rejected(self) -> None:
        self._assert_rejected(
            "Frigate\\+ is not allowed",
            models=[{"devices": ["cpu"], "path": "plus://test-model"}],
        )

    def test_safe_mode_loads_with_plus_api_key(self) -> None:
        os.environ["PLUS_API_KEY"] = "test-key"

        config = FrigateConfig.parse(DEFAULT_CONFIG, is_json=False, safe_load=True)

        self.assertTrue(config.safe_mode)

    def test_guard_can_be_disabled_explicitly(self) -> None:
        config = FrigateConfig.parse_object(
            self._config(
                highonswift_strict_commercial=False,
                face_recognition={"enabled": True},
                semantic_search={"enabled": True, "model": "jinav1"},
            )
        )

        self.assertTrue(config.semantic_search.enabled)
        self.assertTrue(config.face_recognition.enabled)


if __name__ == "__main__":
    unittest.main()
