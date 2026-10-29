#!/bin/bash

# Creates container

cd ..

docker run --gpus all -it --rm --ipc=host   -v $HOME/.cache/huggingface:/root/.cache/huggingface   -v ${PWD}:/workspace -w /workspace   nvcr.io/nvidia/pytorch:25.03-py3