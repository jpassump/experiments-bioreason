FROM nvcr.io/nvidia/pytorch:25.03-py3

# Unset NVIDIA pip constraints

ENV PIP_CONSTRAINT=/dev/null

# Set working directory

WORKDIR /workspace

# Copy and install bioreason

COPY BioReason-Pro/ ./BioReason-Pro/

RUN pip install esm --no-deps

RUN pip install -e ./BioReason-Pro --no-deps

COPY experiments-bioreason/requirements.txt .

#COPY experiments-bioreason/gpu_requirements.txt .

RUN pip install -r requirements.txt --no-deps

#RUN pip install -r gpu_requirements.txt --no-deps

RUN pip install flash-attn --no-build-isolation --no-cache-dir

RUN pip install torchmetrics --no-deps

CMD ["/bin/bash"]