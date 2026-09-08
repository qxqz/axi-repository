#!/usr/bin/bash
# axi2 conda 환경 구성 Slurm 배치 잡
# 제출 방법: sbatch scripts/setup_axi2_env.sh

#SBATCH -J setup-axi2-env
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ugrad_advisor_x
#SBATCH -w moana-u2
#SBATCH -t 1-0
#SBATCH -o logs/%A-setup-axi2.out

echo "======== axi2 환경 구성 시작 ========"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Time: $(date)"

CONDA_ROOT=/data/cyclamen/anaconda3
ENV_NAME=axi2
REPO_ROOT=/data/cyclamen/repos/202609

mkdir -p "${REPO_ROOT}/logs"

# conda 초기화
source "${CONDA_ROOT}/bin/activate"

# 기존 환경 제거
echo ""
echo "[1/6] 기존 ${ENV_NAME} 환경 확인..."
if conda env list | grep -q "^${ENV_NAME} "; then
    echo "  기존 ${ENV_NAME} 환경 제거 중..."
    conda env remove -n "${ENV_NAME}" -y
    echo "  제거 완료"
else
    echo "  기존 환경 없음 (건너뜀)"
fi

# Python 3.11 기반 새 환경 생성
echo ""
echo "[2/6] ${ENV_NAME} 환경 생성 (Python 3.11)..."
conda create -n "${ENV_NAME}" python=3.11 -y
conda activate "${ENV_NAME}"
echo "  활성 환경: $(conda info --envs | grep '\*' | awk '{print $1}')"

# PyTorch (CUDA 12.1)
echo ""
echo "[3/6] PyTorch (CUDA 12.1) 설치..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
TORCH_EXIT=$?
if [ ${TORCH_EXIT} -ne 0 ]; then
    echo "  PyTorch 설치 실패 (exit code: ${TORCH_EXIT})"
    exit ${TORCH_EXIT}
fi
echo "  PyTorch 설치 완료"

# flash-attn (GPU 노드에서 컴파일, 시간 소요)
echo ""
echo "[4/6] flash-attn 설치 (컴파일 포함, 10~20분 소요)..."
pip install psutil packaging ninja
# PyTorch 2.5.1과 호환되는 flash-attn 버전 지정 설치
pip install "flash-attn==2.7.4.post1" --no-build-isolation
FLASH_EXIT=$?
if [ ${FLASH_EXIT} -ne 0 ]; then
    echo "  flash-attn 설치 실패 (exit code: ${FLASH_EXIT})"
    exit ${FLASH_EXIT}
fi
echo "  flash-attn 설치 완료"

# transformers 및 VLM 의존성
echo ""
echo "[5/6] transformers 및 VLM 의존성 설치..."
pip install \
    "transformers>=4.47.0" \
    accelerate \
    qwen-vl-utils \
    Pillow \
    opencv-python-headless \
    numpy \
    tqdm \
    pyyaml \
    einops \
    timm
DEPS_EXIT=$?
if [ ${DEPS_EXIT} -ne 0 ]; then
    echo "  의존성 설치 실패 (exit code: ${DEPS_EXIT})"
    exit ${DEPS_EXIT}
fi
echo "  의존성 설치 완료"

# 설치 검증
echo ""
echo "[6/6] 설치 검증..."
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA Available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')

import transformers
print(f'Transformers: {transformers.__version__}')

try:
    import flash_attn
    print(f'flash_attn: {flash_attn.__version__} ✓')
except ImportError:
    print('flash_attn: 설치 실패 ✗')
    exit(1)
"
VERIFY_EXIT=$?

echo ""
echo "======== 구성 결과 ========"
if [ ${VERIFY_EXIT} -eq 0 ]; then
    echo "axi2 환경 구성 성공"
    echo "사용법: conda activate axi2"
else
    echo "axi2 환경 구성 실패 (검증 오류)"
    exit ${VERIFY_EXIT}
fi

echo "======== axi2 환경 구성 완료 ========"
echo "Time: $(date)"
