"""Phase 9: RAFT optical flow 전처리 스크립트.

블랙박스 영상에서 ego-motion 보상 후 residual flow를 추출하여 .npy로 저장한다.

처리 파이프라인:
    1. torchvision 내장 RAFT-Large로 raw optical flow 추출 (T-1 쌍)
    2. 배경 픽셀로 Homography 추정 → ego-motion flow 계산
    3. residual_flow = raw_flow - ego_flow (상대차 움직임만)
    4. float16으로 저장 (용량 절약)

출력 shape: (T_fast-1, 2, flow_size, flow_size), float16
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.optical_flow import raft_large, raft_small, Raft_Large_Weights

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.dataset_loader import load_dataset
from src.data.video_dataset_v2 import filter_valid_samples_v2, _sample_frame_indices
from src.models.slowfast_classifier import build_hierarchy_index

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# RAFT 입력 정규화 범위: [0, 1] float32
_RAFT_SIZE = 256  # RAFT 추론 해상도 (정사각형으로 리사이즈)


def _load_frames_for_flow(
    video_path: str,
    indices: List[int],
    raft_size: int = _RAFT_SIZE,
) -> Optional[np.ndarray]:
    """지정 인덱스 프레임을 RAFT 입력용으로 로딩.

    Args:
        video_path: 영상 경로.
        indices: 프레임 인덱스 리스트.
        raft_size: RAFT 입력 해상도 (정사각형).

    Returns:
        (N, raft_size, raft_size, 3) float32 배열 [0,1] 범위.
        실패 시 None.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    idx_set = set(indices)
    frames = []
    frame_idx = 0

    while cap.isOpened() and len(frames) < len(indices):
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx in idx_set:
            frame = cv2.resize(frame, (raft_size, raft_size))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame.astype(np.float32) / 255.0)
        frame_idx += 1
    cap.release()

    if not frames:
        return None

    # 부족한 프레임 패딩
    while len(frames) < len(indices):
        frames.append(frames[-1].copy())

    return np.stack(frames, axis=0)


def _estimate_ego_flow(
    frame1: np.ndarray,
    frame2: np.ndarray,
    raw_flow_hw: np.ndarray,
) -> np.ndarray:
    """Homography 기반 ego-motion flow 추정.

    RANSAC으로 배경 픽셀의 Homography를 추정하고,
    해당 Homography에서 생성한 warp flow를 반환한다.

    Args:
        frame1: (H, W, 3) float32 [0,1] — 이전 프레임.
        frame2: (H, W, 3) float32 [0,1] — 현재 프레임.
        raw_flow_hw: (H, W, 2) float32 — RAFT raw flow.

    Returns:
        (H, W, 2) float32 ego-motion flow. 실패 시 zeros.
    """
    H, W = frame1.shape[:2]

    # 그레이스케일 변환
    gray1 = (frame1[:, :, 0] * 0.299 + frame1[:, :, 1] * 0.587 +
             frame1[:, :, 2] * 0.114)
    gray1 = (gray1 * 255).astype(np.uint8)

    # Shi-Tomasi 코너 검출 (배경 기준점)
    corners = cv2.goodFeaturesToTrack(
        gray1, maxCorners=200, qualityLevel=0.01, minDistance=10
    )
    if corners is None or len(corners) < 4:
        return np.zeros((H, W, 2), dtype=np.float32)

    pts1 = corners.reshape(-1, 2)
    # raw_flow로 pts2 추정 (RAFT 결과 활용)
    flow_at_pts = raw_flow_hw[
        np.clip(pts1[:, 1].astype(int), 0, H - 1),
        np.clip(pts1[:, 0].astype(int), 0, W - 1),
    ]  # (N, 2) — u,v
    pts2 = pts1 + flow_at_pts

    # Homography RANSAC 추정
    try:
        H_mat, mask = cv2.findHomography(
            pts1.reshape(-1, 1, 2),
            pts2.reshape(-1, 1, 2),
            cv2.RANSAC,
            ransacReprojThreshold=3.0,
        )
    except Exception:
        return np.zeros((H, W, 2), dtype=np.float32)

    if H_mat is None:
        return np.zeros((H, W, 2), dtype=np.float32)

    # Homography로 픽셀 좌표 변환
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    ones = np.ones_like(xs)
    coords = np.stack([xs, ys, ones], axis=-1).reshape(-1, 3).astype(np.float64)

    # H_mat @ coord
    warped = (H_mat @ coords.T).T  # (H*W, 3)
    z = warped[:, 2:3]
    z = np.where(np.abs(z) < 1e-8, 1e-8, z)
    warped_norm = (warped[:, :2] / z).reshape(H, W, 2)  # (H, W, 2) — x,y

    # ego flow = 워핑된 좌표 - 원래 좌표
    ego_flow = np.zeros((H, W, 2), dtype=np.float32)
    ego_flow[:, :, 0] = (warped_norm[:, :, 0] - xs).astype(np.float32)  # u
    ego_flow[:, :, 1] = (warped_norm[:, :, 1] - ys).astype(np.float32)  # v

    return ego_flow


def extract_residual_flow(
    video_path: str,
    model: torch.nn.Module,
    device: torch.device,
    t_fast: int = 32,
    flow_size: int = 48,
    late_bias: float = 0.7,
) -> Optional[np.ndarray]:
    """단일 영상에서 residual flow를 추출한다.

    Args:
        video_path: 영상 경로.
        model: RAFT 모델 (GPU 상주).
        device: 연산 디바이스.
        t_fast: Fast pathway 프레임 수 (T_fast).
        flow_size: 출력 flow 해상도 (정사각형).
        late_bias: 후반부 편향 비율.

    Returns:
        (T_fast-1, 2, flow_size, flow_size) float16 배열.
        실패 시 None.
    """
    # 전체 프레임 수 확인
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    total_frames = max(total_frames, 1)

    # Fast 인덱스 샘플링
    fast_indices = _sample_frame_indices(total_frames, t_fast, late_bias)

    # 프레임 로딩
    frames = _load_frames_for_flow(video_path, fast_indices, raft_size=_RAFT_SIZE)
    if frames is None:
        return None

    n_frames = len(frames)
    n_pairs = n_frames - 1
    residual_flows = []

    # 프레임 쌍별 flow 추출
    for i in range(n_pairs):
        f1 = frames[i]    # (H, W, 3)
        f2 = frames[i + 1]

        # RAFT 입력: (1, 3, H, W) float32 [0,1]
        t1 = torch.from_numpy(f1.transpose(2, 0, 1)).unsqueeze(0).to(device)
        t2 = torch.from_numpy(f2.transpose(2, 0, 1)).unsqueeze(0).to(device)

        try:
            with torch.no_grad():
                # RAFT는 리스트 반환, 마지막 요소가 최종 예측
                flow_preds = model(t1, t2)
                raw_flow_t = flow_preds[-1]  # (1, 2, H, W)
        except Exception as e:
            logger.warning(f"RAFT 추론 실패 (pair {i}): {e}")
            residual_flows.append(
                np.zeros((2, flow_size, flow_size), dtype=np.float16)
            )
            continue

        # CPU로 이동
        raw_flow_np = raw_flow_t[0].cpu().numpy()  # (2, H, W) u,v

        # Homography ego-motion 보상
        raw_flow_hw = raw_flow_np.transpose(1, 2, 0)  # (H, W, 2)
        try:
            ego_flow_hw = _estimate_ego_flow(f1, f2, raw_flow_hw)
            residual_hw = raw_flow_hw - ego_flow_hw   # (H, W, 2)
        except Exception:
            residual_hw = raw_flow_hw

        # (H, W, 2) → (2, H, W) → resize → (2, flow_size, flow_size)
        residual_chw = residual_hw.transpose(2, 0, 1)  # (2, H, W)
        residual_t = torch.from_numpy(residual_chw).unsqueeze(0)  # (1, 2, H, W)
        residual_resized = F.interpolate(
            residual_t,
            size=(flow_size, flow_size),
            mode="bilinear",
            align_corners=False,
        )[0]  # (2, flow_size, flow_size)

        residual_flows.append(residual_resized.numpy().astype(np.float16))

    if not residual_flows:
        return None

    # 패딩: t_fast-1 길이 맞추기
    while len(residual_flows) < t_fast - 1:
        residual_flows.append(residual_flows[-1].copy())

    return np.stack(residual_flows[:t_fast - 1], axis=0)  # (T-1, 2, fs, fs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 9: RAFT residual flow 전처리")
    parser.add_argument(
        "--dataset_root",
        default="/data/cyclamen/repos/blackbox-analysis/data/"
                "095.교통사고_영상_데이터/01.데이터",
    )
    parser.add_argument("--mapping_path", default="configs/mapping.json")
    parser.add_argument("--hierarchy_path", default="configs/hierarchy.json")
    parser.add_argument("--output_dir",
                        default="/local_datasets/cyclamen/202609/flow")
    parser.add_argument("--split", default="Training",
                        choices=["Training", "Validation"])
    parser.add_argument("--object_id", type=int, default=0,
                        help="사고 객체 필터 (0=차대차)")
    parser.add_argument("--t_fast", type=int, default=32)
    parser.add_argument("--flow_size", type=int, default=48)
    parser.add_argument("--use_small", action="store_true",
                        help="RAFT-Small 사용 (VRAM 절약)")
    parser.add_argument("--resume", action="store_true",
                        help="이미 추출된 파일 건너뜀")
    parser.add_argument("--debug", action="store_true",
                        help="10개 영상만 처리")
    args = parser.parse_args()

    import json
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # RAFT 모델 로드
    logger.info(f"RAFT {'Small' if args.use_small else 'Large'} 로드 중...")
    if args.use_small:
        from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
        raft = raft_small(weights=Raft_Small_Weights.DEFAULT).to(device).eval()
    else:
        raft = raft_large(weights=Raft_Large_Weights.DEFAULT).to(device).eval()
    logger.info("RAFT 로드 완료")

    # 계층 인덱스 로드
    with open(args.mapping_path, encoding="utf-8") as f:
        mapping = json.load(f)
    with open(args.hierarchy_path, encoding="utf-8") as f:
        hierarchy = json.load(f)
    h_index = build_hierarchy_index(hierarchy, mapping)

    # 데이터셋 로드
    logger.info(f"[{args.split}] 데이터셋 로드 중...")
    samples = load_dataset(args.dataset_root, split=args.split, cache=True)
    items = filter_valid_samples_v2(samples, h_index, object_id=args.object_id)
    logger.info(f"유효 샘플: {len(items)}")

    if args.debug:
        items = items[:10]
        logger.info("디버그 모드: 10개만 처리")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    success = skip = fail = 0

    for i, item in enumerate(items):
        video_path = str(item["sample"].video_path)
        video_id = Path(video_path).stem
        out_path = output_dir / f"{video_id}_flow.npy"

        if args.resume and out_path.exists():
            skip += 1
            continue

        try:
            flow = extract_residual_flow(
                video_path=video_path,
                model=raft,
                device=device,
                t_fast=args.t_fast,
                flow_size=args.flow_size,
                late_bias=0.7,
            )
            if flow is None:
                logger.warning(f"[{i+1}/{len(items)}] 실패 (None): {video_id}")
                fail += 1
                continue

            np.save(str(out_path), flow)
            success += 1

            if (i + 1) % 100 == 0:
                logger.info(
                    f"진행: {i+1}/{len(items)} | "
                    f"성공={success} 건너뜀={skip} 실패={fail}"
                )
        except Exception as e:
            logger.warning(f"[{i+1}/{len(items)}] 예외: {video_id} — {e}")
            fail += 1

    logger.info(
        f"\n완료: 성공={success} | 건너뜀={skip} | 실패={fail} | "
        f"저장 경로={output_dir}"
    )


if __name__ == "__main__":
    main()
