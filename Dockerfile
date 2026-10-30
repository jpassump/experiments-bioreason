FROM nvcr.io/nvidia/pytorch:25.04-py3

# Unset NVIDIA pip constraints

ENV PIP_CONSTRAINT=/dev/null

# Set working directory

WORKDIR /workspace

# Copy and install bioreason

COPY BioReason-Pro/ ./BioReason-Pro/

RUN pip install -e ./BioReason-Pro --no-deps

COPY experiments-bioreason/requirements.txt .

RUN pip install -r requirements.txt --no-deps

RUN python -c "import torch; print('Torch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"

CMD ["/bin/bash"]