#!/bin/bash

# Creates container

cd ..

docker build -t bioreason-container -f experiments-bioreason/Dockerfile .

# docker run --gpus all -it --rm --ipc=host   -v $HOME/.cache/huggingface:/root/.cache/huggingface   -v ${PWD}:/workspace -w /workspace nvcr.io/nvidia/pytorch:25.04-py3

docker run --gpus all -it --rm --ipc=host   -v $HOME/.cache/huggingface:/root/.cache/huggingface   -v ${PWD}:/workspace -w /workspace bioreason-container