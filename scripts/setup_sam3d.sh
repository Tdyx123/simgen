#!/usr/bin/env bash
# Local dependencies for the mesh-only worker, tested with Python 3.11 and torch 2.7.1+cu126.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .samdeps .models/code
checkout() {
    local repo=$1 revision=$2 dest=".models/code/$3"
    if [[ ! -d "$dest" ]]; then
        local tmp
        tmp=$(mktemp -d .models/code/download-XXXXXXXX)
        curl -fLsS --retry 3 "https://codeload.github.com/$repo/tar.gz/$revision" |
            tar -xz --strip-components=1 -C "$tmp"
        mv "$tmp" "$dest"
    fi
}
checkout facebookresearch/sam-3d-objects f91db411c50efee93d8db7aeb323885650f6f722 sam-3d-objects-main
checkout facebookresearch/dinov2 7764ea0f912e53c92e82eb78a2a1631e92725fc8 dinov2-main
checkout facebookresearch/pytorch3d 590f1630a5c83e053d7f34af2b2c0b4cb3794282 pytorch3d-src
if [[ ! -e .models/code/pytorch3d ]]; then
    ln -s pytorch3d-src/pytorch3d .models/code/pytorch3d
fi
python scripts/prepare_sam3d.py
# Isolate the extra packages from the robot environment and its existing PyTorch.
python -m pip install --target .samdeps --no-deps \
    easydict loguru hydra-core==1.3.8 omegaconf==2.3.0 antlr4-python3-runtime==4.9.3 \
    fvcore iopath yacs timm torchdiffeq portalocker parameterized spconv-cu126==2.3.8 \
    cumm-cu126==0.8.2 pccm ccimport pybind11 fire lark termcolor ninja optree \
    einops-exts fast-simplification astor importlib-resources plyfile \
    'https://github.com/microsoft/MoGe/archive/7ff472ddecc2f05fa2efc5396337b3e0de5f7247.zip' \
    'https://github.com/EasternJournalist/utils3d/archive/f790a93df118c5efdcd89f0e59dac0d086588b0f.zip'
if [[ ! -f .models/moge-vitl.pt ]]; then
    curl --retry 3 -fLsS -C - https://huggingface.co/Ruicheng/moge-vitl/resolve/main/model.pt -o .models/moge-vitl.pt.part
    mv .models/moge-vitl.pt.part .models/moge-vitl.pt
fi
