"""Focused tests for the joint CASIA/CoMoFoD pipeline."""

import unittest
from collections import Counter

import torch
from PIL import Image

from .comofod_joint_data import _assign_source_splits
from .joint_dataset import _letterbox
from .joint_mobilenet_localizer import MobileNetV2Localizer, joint_loss


class JointLocalizerTests(unittest.TestCase):
    def test_group_split_assigns_each_source_once_and_all_splits(self):
        groups = {
            f"source-{index}": {
                "cases": [f"{index:03d}"],
                "transform_counts": Counter({
                    ("translation", "rotation", "scaling", "distortion", "combination")[index % 5]: 1
                }),
            }
            for index in range(20)
        }

        assignment, info = _assign_source_splits(groups, seed=4, attempts=100)

        self.assertEqual(set(assignment), set(groups))
        self.assertEqual(set(assignment.values()), {"train", "validation", "test"})
        self.assertEqual(info["groups_per_split"], {"train": 14, "validation": 3, "test": 3})

    def test_binary_mask_resize_preserves_binary_values(self):
        mask = Image.new("L", (512, 512), 0)
        mask.paste(255, (100, 100, 300, 300))

        resized = _letterbox(mask, 256, mask=True)

        self.assertEqual(resized.size, (256, 256))
        self.assertLessEqual(len(resized.getcolors(maxcolors=65536)), 2)

    def test_joint_model_returns_image_logits_and_full_resolution_mask(self):
        model = MobileNetV2Localizer(pretrained=False).eval()
        with torch.inference_mode():
            outputs = model(torch.zeros(1, 3, 256, 256))

        self.assertEqual(tuple(outputs["class_logits"].shape), (1, 2))
        self.assertEqual(tuple(outputs["mask_logits"].shape), (1, 1, 256, 256))

    def test_casia_without_masks_has_classification_loss_only(self):
        outputs = {
            "class_logits": torch.tensor([[1.0, 0.0]], requires_grad=True),
            "mask_logits": torch.zeros(1, 1, 8, 8, requires_grad=True),
        }
        total, classification, localization = joint_loss(
            outputs,
            torch.tensor([0]),
            torch.zeros(1, 1, 8, 8),
            torch.tensor([False]),
        )

        self.assertAlmostEqual(float(total.detach()), float(classification.detach()), places=6)
        self.assertEqual(float(localization.detach()), 0.0)
        total.backward()
        self.assertIsNotNone(outputs["class_logits"].grad)
        self.assertIsNone(outputs["mask_logits"].grad)


if __name__ == "__main__":
    unittest.main()
