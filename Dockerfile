# GPU-SDF (ICRA 2026): scores the released Replica meshes and runs one forward pass of the model.
# No training. Usage, from the repository root:
#
#   docker build -t gpu-sdf:demo .
#   mkdir -p data
#   docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/data:/data" gpu-sdf:demo python docker/fetch_data.py /data
#   docker run --rm --gpus all -v "$PWD/data:/data:ro" gpu-sdf:demo
#
# A CUDA GPU is needed: cull_mesh.py, tiny-cuda-nn and the hash encoder call CUDA directly.
# CUDA_ARCH is the GPU generation to compile for (8.6 = RTX 30xx, the only one tested).

# ---- build stage: CUDA compiler, not part of the final image ----
FROM nvidia/cuda:11.6.2-cudnn8-devel-ubuntu20.04 AS build

ARG CUDA_ARCH=8.6
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    MAX_JOBS=2 \
    CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST=${CUDA_ARCH}

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-dev python3-pip python3-venv git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN pip install --upgrade "pip==24.0" "setuptools==65.7.0" "wheel==0.42.0" \
    && pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 \
        --extra-index-url https://download.pytorch.org/whl/cu116

# The repository has no requirements file: versions chosen for Python 3.8 / torch 1.13.
RUN pip install numpy==1.23.5 scipy==1.10.1 trimesh==4.0.5 open3d-cpu==0.17.0 \
        opencv-python-headless==4.8.1.78 scikit-image==0.21.0 scikit-learn==1.3.2 \
        matplotlib==3.7.5 omegaconf==2.3.0 plyfile==1.0.3 imageio==2.34.0 pyrender==0.1.45 \
        tensorboard==2.14.0 huggingface-hub==0.24.7 tqdm==4.66.5 ninja==1.11.1.1 networkx==3.1

# models/system.py imports nerfacc.cuda and ContractionType, an old nerfacc interface.
RUN pip install nerfacc==0.3.5+pt113cu116 \
        -f https://nerfacc-bucket.s3.us-west-2.amazonaws.com/whl/torch-1.13.0_cu116.html

RUN git clone --depth 1 --branch v1.6 --recursive --shallow-submodules \
        https://github.com/NVlabs/tiny-cuda-nn.git /opt/tiny-cuda-nn \
    && cd /opt/tiny-cuda-nn/bindings/torch \
    && TCNN_CUDA_ARCHITECTURES=$(echo "${CUDA_ARCH}" | tr -d .) pip install --no-build-isolation .

# models/hash_encoder/backend.py compiles the CUDA hash encoder at its first import: do it here.
WORKDIR /opt/gpu-sdf
COPY models/hash_encoder models/hash_encoder
RUN python -c "from models.hash_encoder import backend; print(backend.backend)"

# ---- final image ----
FROM ubuntu:20.04

ARG CUDA_ARCH=8.6
# CUDA_HOME, TORCH_CUDA_ARCH_LIST: the same values as above, so that backend.py finds its build up to date.
# g++ stays because torch.utils.cpp_extension.load looks for a compiler even then.
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST=${CUDA_ARCH}

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        python3 python3-distutils ca-certificates g++ \
        libgl1 libglib2.0-0 libgomp1 libx11-6 libegl1 libosmesa6 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 demo

COPY --from=build /opt/venv /opt/venv
COPY --chown=demo:demo . /opt/gpu-sdf
COPY --from=build --chown=demo:demo /opt/gpu-sdf/models/hash_encoder /opt/gpu-sdf/models/hash_encoder
USER demo
WORKDIR /opt/gpu-sdf
# Fails here, and not later, if the compiled hash encoder cannot be loaded.
RUN python -c "from models.hash_encoder import backend; print(backend.backend)"

CMD ["bash", "docker/run_demo.sh"]
