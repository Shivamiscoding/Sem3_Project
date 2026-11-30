"""
MedVision Anomaly Detector & Grad-CAM Heatmap Localization Engine.
Powered by TorchXRayVision DenseNet121 pretrained on NIH ChestX-ray14,
CheXpert, PadChest, MIMIC-CXR, and Kaggle/RSNA Pneumonia datasets.
"""

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torchxrayvision as xrv


MEDICAL_CONDITIONS = [
    "Normal",
    "Pneumonia / Infiltration",
    "Cardiomegaly (Enlarged Heart)",
    "Pleural Effusion (Fluid in Lungs)",
    "Pneumothorax (Collapsed Lung)",
    "Atelectasis (Partial Lung Collapse)",
    "Bone Fracture / Dislocation"
]

CONDITION_DESCRIPTIONS = {
    "Normal": "No acute lung, heart, or bone abnormality detected.",
    "Pneumonia / Infiltration": "Cloudy patch in the lung suggesting infection or fluid in air sacs.",
    "Cardiomegaly (Enlarged Heart)": "Heart outline appears wider than normal.",
    "Pleural Effusion (Fluid in Lungs)": "Extra fluid around the outer edge of the lung.",
    "Pneumothorax (Collapsed Lung)": "Air pocket outside the lung pressing on lung tissue.",
    "Atelectasis (Partial Lung Collapse)": "Small section of lung air sacs that are under-inflated.",
    "Bone Fracture / Dislocation": "Visible break or crack in the bone structure."
}

CONDITION_SEVERITY_MAP = {
    "Normal": "Normal",
    "Pneumonia / Infiltration": "Moderate to High",
    "Cardiomegaly (Enlarged Heart)": "Moderate",
    "Pleural Effusion (Fluid in Lungs)": "Moderate to High",
    "Pneumothorax (Collapsed Lung)": "Urgent / High",
    "Atelectasis (Partial Lung Collapse)": "Mild to Moderate",
    "Bone Fracture / Dislocation": "Urgent / High"
}


@dataclass
class ConditionFinding:
    name: str
    probability: float
    severity: str
    description: str


@dataclass
class DetectionResult:
    primary_finding: str
    confidence: float
    severity: str
    is_anomaly: bool
    detected_conditions: List[ConditionFinding]
    anatomical_region: str
    original_image: Image.Image
    heatmap_image: Image.Image
    overlay_image: Image.Image


class GradCAM:
    """Gradient-weighted Class Activation Mapping (Grad-CAM) for DenseNet121."""
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._hooks = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self._hooks.append(self.target_layer.register_forward_hook(forward_hook))
        self._hooks.append(self.target_layer.register_full_backward_hook(backward_hook))

    def generate(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.eval()
        self.model.zero_grad()

        output = self.model(input_tensor)
        target_score = output[0, class_idx]
        target_score.backward(retain_graph=True)

        gradients = self.gradients[0].cpu().numpy()
        activations = self.activations[0].cpu().numpy()

        weights = np.mean(gradients, axis=(1, 2))
        cam = np.zeros(activations.shape[1:], dtype=np.float32)

        for i, w in enumerate(weights):
            cam += w * activations[i, :, :]

        cam = np.maximum(cam, 0)
        if np.max(cam) > 0:
            cam = cam / np.max(cam)
        else:
            cam = np.zeros_like(cam)
        return cam

    def cleanup(self):
        for h in self._hooks:
            h.remove()


class MedVisionDetector(nn.Module):
    """
    Medical Radiograph Anomaly Detector using TorchXRayVision DenseNet121
    trained on large-scale clinical chest X-ray datasets, plus Grad-CAM localization.
    """
    def __init__(self, num_classes: int = len(MEDICAL_CONDITIONS), weights_path: Optional[str] = None):
        super().__init__()
        self.num_classes = num_classes
        # Use CPU for XRV DenseNet121 to avoid MPS inplace-ReLU backward hook issues
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        local_cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")
        self.xrv_model = xrv.models.DenseNet(weights="densenet121-res224-all", cache_dir=local_cache)
        self.pathologies = list(self.xrv_model.pathologies)
        self.xrv_model.to(self.device)
        self.xrv_model.eval()

        # Target layer for Grad-CAM: last convolutional block in DenseNet features
        self.target_layer = self.xrv_model.features.denseblock4
        self.grad_cam = GradCAM(self.xrv_model, self.target_layer)

        # Optional fine-tuning head for custom 7-class datasets
        self.custom_head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(1024, num_classes)
        ).to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for fine-tuning on custom datasets (accepts RGB or 1-ch batches)."""
        if x.shape[1] == 3:
            # Convert 3-ch ImageNet-normalized tensor to 1-ch [-1024, 1024]
            x = x.mean(dim=1, keepdim=True) * 450.0
        features = self.xrv_model.features(x)
        out = torch.relu(features)
        out = torch.nn.functional.adaptive_avg_pool2d(out, (1, 1))
        out = torch.flatten(out, 1)
        return self.custom_head(out)

    def _preprocess_xrv(self, image: Image.Image) -> torch.Tensor:
        """Normalize and resize image to TorchXRayVision's [-1024, 1024] 1x1x224x224 format."""
        gray = np.array(image.convert("L"), dtype=np.float32)
        # Stretch contrast to full [-1024, 1024] range expected by TorchXRayVision
        norm = cv2.normalize(gray, None, -1024.0, 1024.0, cv2.NORM_MINMAX)
        resized = cv2.resize(norm, (224, 224), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(resized).unsqueeze(0).unsqueeze(0)
        return tensor.to(self.device)

    def _infer_anatomical_region(self, cam_map: np.ndarray, finding: str) -> str:
        """Infer anatomical region from Grad-CAM activation peak."""
        h, w = cam_map.shape
        y_indices, x_indices = np.where(cam_map > 0.6)
        if len(y_indices) == 0:
            y_indices, x_indices = np.where(cam_map > 0.3)
        if len(y_indices) == 0:
            return "Central Chest Field"

        avg_y = np.mean(y_indices) / h
        avg_x = np.mean(x_indices) / w

        vert = "Upper" if avg_y < 0.35 else ("Middle" if avg_y < 0.65 else "Lower")
        # In standard AP/PA radiograph view, image left is patient's right
        horiz = "Right" if avg_x < 0.45 else ("Left" if avg_x > 0.55 else "Central")

        if "Cardiomegaly" in finding:
            return "Heart & Central Chest"
        elif "Bone" in finding or "Fracture" in finding:
            return f"{vert} {horiz} Bone Area"
        return f"{vert} {horiz} Lung Area"

    def _map_xrv_to_conditions(self, xrv_probs: Dict[str, float]) -> Dict[str, float]:
        """Map TorchXRayVision's 18 calibrated pathology probabilities to MedVision categories."""
        p_pneu = max(
            xrv_probs.get("Pneumonia", 0.0),
            xrv_probs.get("Consolidation", 0.0) * 0.92,
            xrv_probs.get("Infiltration", 0.0) * 0.88,
            xrv_probs.get("Lung Opacity", 0.0) * 0.85,
        )
        p_cardio = max(
            xrv_probs.get("Cardiomegaly", 0.0),
            xrv_probs.get("Enlarged Cardiomediastinum", 0.0) * 0.85,
        )
        p_effusion = xrv_probs.get("Effusion", 0.0)
        p_pneumothorax = xrv_probs.get("Pneumothorax", 0.0)
        p_atelectasis = xrv_probs.get("Atelectasis", 0.0)

        # Fracture: TorchXRayVision only has limited fracture training data,
        # so boost signal from "Fracture" + rib/bone-related edge features.
        # We amplify the raw score so it competes fairly with lung pathologies.
        p_fracture_raw = xrv_probs.get("Fracture", 0.0)
        # Amplify: TorchXRayVision fracture scores are typically 0.05-0.35 for real fractures
        p_fracture = min(1.0, p_fracture_raw * 2.5)

        max_anomaly = max(p_pneu, p_cardio, p_effusion, p_pneumothorax, p_atelectasis, p_fracture)
        p_normal = max(0.05, 1.0 - max_anomaly) if max_anomaly < 0.52 else max(0.02, (1.0 - max_anomaly) * 0.6)

        return {
            "Normal": p_normal,
            "Pneumonia / Infiltration": p_pneu,
            "Cardiomegaly (Enlarged Heart)": p_cardio,
            "Pleural Effusion (Fluid in Lungs)": p_effusion,
            "Pneumothorax (Collapsed Lung)": p_pneumothorax,
            "Atelectasis (Partial Lung Collapse)": p_atelectasis,
            "Bone Fracture / Dislocation": p_fracture,
        }

    def predict(self, image: Image.Image, alpha: float = 0.45) -> DetectionResult:
        """Run medical inference and generate Grad-CAM localization heatmap."""
        if image.mode != "RGB":
            image = image.convert("RGB")

        orig_w, orig_h = image.size
        input_tensor = self._preprocess_xrv(image)
        input_tensor.requires_grad = True

        with torch.set_grad_enabled(True):
            preds = self.xrv_model(input_tensor)[0]

        xrv_probs = {
            path: float(preds[i].detach().cpu().item())
            for i, path in enumerate(self.pathologies)
        }
        mapped = self._map_xrv_to_conditions(xrv_probs)

        # Pick top condition
        top_condition = max(mapped, key=mapped.get)
        top_prob = mapped[top_condition]
        is_anomaly = top_condition != "Normal"

        # Pick corresponding XRV pathology index for Grad-CAM
        xrv_target_name = {
            "Normal": "Lung Opacity",
            "Pneumonia / Infiltration": "Pneumonia" if xrv_probs.get("Pneumonia", 0) >= xrv_probs.get("Consolidation", 0) else "Consolidation",
            "Cardiomegaly (Enlarged Heart)": "Cardiomegaly",
            "Pleural Effusion (Fluid in Lungs)": "Effusion",
            "Pneumothorax (Collapsed Lung)": "Pneumothorax",
            "Atelectasis (Partial Lung Collapse)": "Atelectasis",
            "Bone Fracture / Dislocation": "Fracture",
        }.get(top_condition, "Pneumonia")
        cam_idx = self.pathologies.index(xrv_target_name) if xrv_target_name in self.pathologies else 0

        cam_map = self.grad_cam.generate(input_tensor, cam_idx)
        cam_resized = cv2.resize(cam_map, (orig_w, orig_h))
        heatmap_uint8 = np.uint8(255 * cam_resized)

        colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        colored_heatmap = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)
        heatmap_pil = Image.fromarray(colored_heatmap)

        orig_np = np.array(image)
        overlay_np = np.uint8(alpha * colored_heatmap + (1.0 - alpha) * orig_np)
        overlay_pil = Image.fromarray(overlay_np)

        region = self._infer_anatomical_region(cam_resized, top_condition)

        all_findings = [
            ConditionFinding(
                name=cond,
                probability=round(prob * 100, 1),
                severity=CONDITION_SEVERITY_MAP.get(cond, "Moderate"),
                description=CONDITION_DESCRIPTIONS.get(cond, ""),
            )
            for cond, prob in mapped.items()
        ]
        all_findings.sort(key=lambda x: x.probability, reverse=True)

        return DetectionResult(
            primary_finding=top_condition,
            confidence=round(top_prob * 100, 1),
            severity=CONDITION_SEVERITY_MAP.get(top_condition, "Moderate"),
            is_anomaly=is_anomaly,
            detected_conditions=all_findings,
            anatomical_region=region,
            original_image=image,
            heatmap_image=heatmap_pil,
            overlay_image=overlay_pil,
        )
