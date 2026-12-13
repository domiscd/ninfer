import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from tools.convert.official_recipes import RECIPES
from tools.convert.qwen_resources import load_qwen_resources


class LightOnOCRTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.geometry = dict(patch_size=16, temporal_patch_size=2, spatial_merge_size=2)
        self.processor = dict(patch_size=16, temporal_patch_size=2, merge_size=2)
        self.write("tokenizer.json", {"model": {"vocab": {"word": 0}}})
        self.write("tokenizer_config.json", {})
        self.write("generation_config.json", {})
        (self.root / "chat_template.jinja").write_text("{{ messages }}")
        self.write("processor_config.json", {
            "image_processor": dict(self.processor, resample=3),
            "video_processor": dict(self.processor, fps=2),
        })

    def write(self, filename, data):
        (self.root / filename).write_text(json.dumps(data))

    def read(self, overrides=None):
        refs, payloads, _, _ = load_qwen_resources(
            self.root, vocab_size=1, vision_config=self.geometry, overrides=overrides
        )
        return {k: json.loads(payloads[v]) for k, v in refs["vision"].items()}

    def test_nested_processors(self):
        processors = self.read()
        self.assertEqual(processors["preprocessor_config.json"], dict(self.processor, resample=3))
        self.assertEqual(processors["video_preprocessor_config.json"], dict(self.processor, fps=2))

    def test_resource_precedence(self):
        role = "preprocessor_config.json"
        self.write(role, dict(self.processor, resample=2))
        self.assertEqual(self.read()[role]["resample"], 2)
        self.write("custom.json", dict(self.processor, resample=1))
        self.assertEqual(self.read({role: self.root / "custom.json"})[role]["resample"], 1)

    def test_missing_or_inconsistent_processor(self):
        self.write("processor_config.json", {"image_processor": self.processor})
        with self.assertRaisesRegex(ValueError, "video_processor"):
            self.read()
        self.write("processor_config.json", {
            "image_processor": dict(self.processor, patch_size=32),
            "video_processor": self.processor,
        })
        with self.assertRaisesRegex(ValueError, "patch_size differs"):
            self.read()

    def test_standalone_processors_do_not_parse_unrelated_combined_config(self):
        self.write("preprocessor_config.json", self.processor)
        self.write("video_preprocessor_config.json", self.processor)
        (self.root / "processor_config.json").write_text("not a processor")
        self.assertEqual(self.read()["video_preprocessor_config.json"], self.processor)

    def test_reject_incompatible_recipe_inputs(self):
        for components, config in [
            (("text",), {"hidden_size": 1024}),
            (("text", "vision"), {"hidden_size": 2048}),
            (("text", "vision"), {"hidden_size": 1024, "num_experts": 32}),
        ]:
            with self.subTest(components=components, config=config):
                model = SimpleNamespace(
                    components=components, config=dict(config, tie_word_embeddings=True)
                )
                with self.assertRaises(ValueError):
                    RECIPES["lightonocr_3_0_8b"](model, Mock(), None)

    def test_tied_vocabulary(self):
        convert = RECIPES["lightonocr_3_0_8b"]
        model = SimpleNamespace(components=("text", "vision"),
                                config=dict(hidden_size=1024, tie_word_embeddings=True))
        recipe = Mock()
        convert(model, recipe, None)
        recipe.share.assert_called_once_with("text/output_head", "text/token_embedding")
        model.config["tie_word_embeddings"] = False
        with self.assertRaisesRegex(ValueError, "tied"):
            convert(model, recipe, None)
