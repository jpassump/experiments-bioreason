FROM nvcr.io/nvidia/pytorch:25.03-py3

# Unset NVIDIA pip constraints

ENV PIP_CONSTRAINT=/dev/null

# Set working directory

WORKDIR /workspace

# Copy and install bioreason

COPY BioReason-Pro/ ./BioReason-Pro/

RUN pip install -e ./BioReason-Pro --no-deps

COPY experiments-bioreason/requirements.txt .

RUN pip install -r requirements.txt --no-deps

RUN pip install vllm==0.9.0 --no-deps

RUN pip install deepspeed --no-deps

CMD ["/bin/bash"]