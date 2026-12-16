#!/usr/bin/env bash
# 글자 검출(CRAFT)용 환경. torch 는 gpu_st 것을 함께 쓴다. 캐시/임시 파일은 multimodal 안.
set -euo pipefail
R=/data/project/smjeon/multimodal
export UV_CACHE_DIR=$R/cache/uv XDG_CACHE_HOME=$R/cache TMPDIR=$R/cache/tmp
UV=$R/tools/uv-x86_64-unknown-linux-gnu/uv
PY=$R/envs/ocr/bin/python
$UV venv --python $R/tools/python/cpython-3.11-linux-x86_64-gnu/bin/python3.11 $R/envs/ocr
$UV pip install --python $PY --no-deps easyocr
$UV pip install --python $PY opencv-python-headless scikit-image scipy python-bidi pyclipper shapely PyYAML numpy pillow
SP=$($PY -c 'import site; print(site.getsitepackages()[0])')
GP=$($R/envs/gpu_st/bin/python -c 'import site; print(site.getsitepackages()[0])')
echo "$GP" > "$SP/share_gpu_st.pth"
mkdir -p $R/cache/easyocr
$PY -I -c 'import torch, easyocr, cv2; print("torch", torch.__version__, "easyocr", easyocr.__version__, "cv2", cv2.__version__, "gpu", torch.cuda.is_available())'
