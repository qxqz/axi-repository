"""Phase 30: Ego-compensated trajectory 사전 추출.

모든 샘플에 대해 ego motion 보정된 trajectory를 추출하여 .npy 캐시로 저장한다.
영상 I/O + homography 추정이 무겁기 때문에 학습 전 1회 실행.

사용법:
    python src/phase30_preprocess.py \
        --split Training \
        --output /local_datasets/cyclamen/202609/ego_traj_cache_Training.npy \
        --stride 3
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset_loader import load_dataset
from src.data.video_dataset_v2 import filter_valid_samples_v2
from src.models.ego_motion import extract_ego_compensated_trajectory
from src.models.slowfast_classifier import build_hierarchy_index
from src.models.trajectory_encoder import TRAJ_CHANNELS, TRAJ_T

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DATASET_ROOT = (
    "/data/cyclamen/repos/blackbox-analysis/data/"
    "095.교통사고_영상_데이터/01.데이터"
)
MAPPING_PATH = "configs/mapping.json"
HIERARCHY_PATH = "configs/hierarchy.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="Training", choices=["Training", "Validation"])
    parser.add_argument("--output", required=True, help="출력 .npy 파일 경로")
    parser.add_argument("--object_id", type=int, default=0)
    parser.add_argument("--stride", type=int, default=3,
                        help="프레임 샘플링 간격 (기본=3, 속도/정확도 트레이드오프)")
    args = parser.parse_args()

    with open(MAPPING_PATH, encoding="utf-8") as f:
        mapping = json.load(f)
    with open(HIERARCHY_PATH, encoding="utf-8") as f:
        hierarchy = json.load(f)
    h_index = build_hierarchy_index(hierarchy, mapping)

    logger.info(f"[데이터] {args.split} split 로드 중...")
    samples = load_dataset(DATASET_ROOT, split=args.split, cache=True)
    items = filter_valid_samples_v2(samples, h_index, object_id=args.object_id)
    logger.info(f"  유효 샘플: {len(items)}")

    # trajectory 추출
    all_trajs = np.zeros((len(items), TRAJ_T, TRAJ_CHANNELS), dtype=np.float32)
    # video_name → index 매핑 (학습 시 lookup용)
    video_names = []

    t0 = time.time()
    for i, item in enumerate(items):
        sample = item["sample"]
        video_path = sample.video_path
        image_labels = sample.image_labels
        video_names.append(sample.video_name)

        traj = extract_ego_compensated_trajectory(
            video_path, image_labels,
            T=TRAJ_T, sample_stride=args.stride,
        )
        all_trajs[i] = traj

        if (i + 1) % 100 == 0:
            elapsed = time.time() - t0
            eta = elapsed / (i + 1) * (len(items) - i - 1)
            logger.info(
                f"  [{i + 1}/{len(items)}] "
                f"경과 {elapsed / 60:.1f}분, ETA {eta / 60:.1f}분"
            )

    elapsed = time.time() - t0
    logger.info(f"추출 완료: {len(items)}건, {elapsed / 60:.1f}분 소요")

    # 저장: trajectory array + video_name list
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(output_path), all_trajs)
    logger.info(f"✓ trajectory 저장: {output_path} — shape {all_trajs.shape}")

    # video_name index 저장 (JSON)
    names_path = output_path.with_suffix(".json")
    with open(names_path, "w", encoding="utf-8") as f:
        json.dump(video_names, f, ensure_ascii=False)
    logger.info(f"✓ video_name 인덱스 저장: {names_path}")


if __name__ == "__main__":
    main()
