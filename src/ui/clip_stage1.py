"""CLIP 기반 Stage 1 분류기 — 사고 객체(object) + 장소(place) 예측.

torch/transformers는 load_clip_model() 호출 시점에만 임포트하므로
mock 모드에서는 torch 없이도 동작한다.

사용 예:
    ctx = load_clip_model("/path/to/clip_accident.pt")
    result = predict_object_place("/path/to/video.mp4", ctx)
    # result["object_top3"] = [(0, "차대차", 92.1), ...]
    # result["place_top3"]  = [(0, "직선도로", 78.3), ...]
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

logger = logging.getLogger(__name__)

MAPPING_PATH = str(_REPO_ROOT / "configs" / "mapping.json")
DEFAULT_CLIP_CKPT = (
    "/data/cyclamen/repos/202609/outputs/checkpoints/clip_stage1/clip_accident_best.pt"
)


def load_clip_model(ckpt_path: str) -> Dict:
    """체크포인트를 로드하고 추론 컨텍스트를 반환한다."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import CLIPModel, CLIPProcessor

    # ── 모델 클래스 정의 (로드 시점에 nn.Module 사용) ──────────────────────

    class TemporalAttention(nn.Module):
        def __init__(self, embed_dim: int):
            super().__init__()
            self.query = nn.Linear(embed_dim, embed_dim)
            self.key = nn.Linear(embed_dim, embed_dim)
            self.value = nn.Linear(embed_dim, embed_dim)
            self.scale = embed_dim ** -0.5

        def forward(self, frame_features):
            q = self.query(frame_features.mean(dim=1, keepdim=True))
            k = self.key(frame_features)
            v = self.value(frame_features)
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            attn = F.softmax(scores, dim=-1)
            return torch.matmul(attn, v).squeeze(1), attn.squeeze(1)

    class CLIPAccidentClassifier(nn.Module):
        def __init__(self, model_name, num_objects, num_places, num_frames, freeze_clip):
            super().__init__()
            self.num_frames = num_frames
            self.clip_model = CLIPModel.from_pretrained(model_name)
            self.clip_model.gradient_checkpointing_enable()
            if freeze_clip:
                for p in self.clip_model.parameters():
                    p.requires_grad = False
            self.embed_dim = self.clip_model.config.projection_dim
            self.temporal_attention = TemporalAttention(self.embed_dim)
            self.object_classifier = nn.Linear(self.embed_dim, num_objects)
            self.place_classifier = nn.Linear(self.embed_dim, num_places)

        def forward(self, images):
            B, T = images.shape[:2]
            flat = images.view(-1, *images.shape[2:])
            feats = self.clip_model.get_image_features(pixel_values=flat)
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
            feats = feats.view(B, T, self.embed_dim)
            video_feat, _ = self.temporal_attention(feats)
            return {
                "object_logits": self.object_classifier(video_feat),
                "place_logits": self.place_classifier(video_feat),
            }

    # ── 로드 ───────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"[CLIP 모델 로드] device={device} | ckpt={ckpt_path}")

    with open(MAPPING_PATH, encoding="utf-8") as f:
        mapping = json.load(f)

    model = CLIPAccidentClassifier(
        model_name="openai/clip-vit-large-patch14",
        num_objects=4,
        num_places=15,
        num_frames=4,
        freeze_clip=True,
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt.get("model_state", ckpt)))
    model.eval()
    logger.info("  CLIP 체크포인트 로드 완료")

    processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    return {
        "model": model,
        "processor": processor,
        "device": device,
        "id_to_object": {int(k): v for k, v in mapping["object"].items()},
        "id_to_place": {int(k): v for k, v in mapping["place"].items()},
    }


def predict_object_place(
    video_path: str,
    ctx: Dict,
    num_frames: int = 4,
    top_k: int = 3,
) -> Dict:
    """영상에서 object/place를 예측한다.

    Returns:
        {
            "object_top3": [(id, name, conf%), ...],
            "place_top3":  [(id, name, conf%), ...],
        }
    """
    import cv2
    import torch
    import torch.nn.functional as F
    from PIL import Image

    model = ctx["model"]
    processor = ctx["processor"]
    device = ctx["device"]
    id_to_object = ctx["id_to_object"]
    id_to_place = ctx["id_to_place"]

    # 영상 앞부분 num_frames 프레임 추출 (early 모드)
    cap = cv2.VideoCapture(video_path)
    total = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
    cap.release()

    indices = set(np.linspace(0, min(total - 1, total // 3), num_frames, dtype=int).tolist())
    cap = cv2.VideoCapture(video_path)
    frames_pil = []
    fi = 0
    while cap.isOpened() and len(frames_pil) < num_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if fi in indices:
            frames_pil.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        fi += 1
    cap.release()

    while len(frames_pil) < num_frames:
        frames_pil.append(frames_pil[-1] if frames_pil else Image.new("RGB", (224, 224)))

    # CLIPProcessor → [1, T, 3, H, W]
    pixel_values = processor(images=frames_pil, return_tensors="pt")["pixel_values"]
    pixel_values = pixel_values.unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(pixel_values)

    def _topk(logits, id_to_name, k):
        probs = F.softmax(logits[0], dim=0).cpu()
        tk = probs.topk(min(k, len(id_to_name)))
        return [
            (idx.item(), id_to_name.get(idx.item(), str(idx.item())), round(conf.item() * 100, 1))
            for idx, conf in zip(tk.indices, tk.values)
        ]

    return {
        "object_top3": _topk(out["object_logits"], id_to_object, top_k),
        "place_top3": _topk(out["place_logits"], id_to_place, top_k),
    }
