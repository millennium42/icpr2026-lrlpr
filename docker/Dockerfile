# Imagem base Python leve (sem CUDA)
FROM python:3.10-slim

# Define diretório de trabalho
WORKDIR /workspace

# 1. Instalar dependências do sistema operacional
# build-essential: compiladores para bibliotecas Python
# ffmpeg, libsm6: necessários para OpenCV
RUN apt-get update && apt-get install -y \
    git \
    wget \
    ffmpeg \
    libsm6 \
    libxext6 \
    build-essential \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# 2. Instalar PyTorch (Versão CPU)
# Usamos --index-url para baixar a versão específica de CPU (muito menor que a de GPU)
RUN pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# 3. Instalar bibliotecas essenciais do projeto
# Cython e numpy primeiro (ajudam na compilação de outras libs)
RUN pip install --no-cache-dir Cython numpy

# Bibliotecas de Visão Computacional e Utilidades
RUN pip install --no-cache-dir \
    basicsr \
    timm \
    pytorch-lightning \
    hydra-core \
    lmdb \
    opencv-python \
    matplotlib \
    scipy \
    pyyaml \
    ipykernel

# Define o comando padrão ao iniciar
CMD ["/bin/bash"]
