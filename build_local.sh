#!/usr/bin/env bash
docker build --progress=plain -f Dockerfile_local . --tag g2/z-ssmnet:latest

# --build-context local_zssmnet=/data/Python/Picai/Z-SSMNet
