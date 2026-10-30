#!/bin/bash

# Ignore constraints
unset PIP_CONSTRAINT

cd BioReason-Pro

# ESM must be installed with --no-deps: it pins a transformers version that conflicts with vllm
pip install esm==3.4.0 --no-deps

# Everything else (torch, vllm, transformers, unsloth, lightning, ...)
pip install -e . --no-deps

#pip install -e . --constraint <(echo "torch==2.7.0a0+7c8ec84dab.nv25.3")

cd ../experiments-bioreason

pip install -r requirements.txt --no-deps

# flash-attn last: it builds against the already-installed torch
pip install flash-attn --no-build-isolation --no-cache-dir

#hf

hf auth login