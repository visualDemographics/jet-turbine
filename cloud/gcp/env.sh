#!/usr/bin/env bash
# Verified GCP Project & macOS Python 3.12 wrapper for KJ-66 Phase 2 Spot Compute Runs
export CLOUDSDK_PYTHON="${CLOUDSDK_PYTHON:-$HOME/.local/share/uv/python/cpython-3.12-macos-aarch64-none/bin/python3.12}"
export GCLOUD="${GCLOUD:-/Users/selle/Documents/GitHub/graphite/co-graphite-reactor/bin/google-cloud-sdk/bin/gcloud}"
export GCP_PROJECT="project-3e0f0056-9440-4604-a15"
export GCP_REGION="europe-west4"
export GCP_ZONE="europe-west4-a"
export GCP_IMAGE_FAMILY="ubuntu-2204-lts"
export GCP_IMAGE_PROJECT="ubuntu-os-cloud"
export GCP_BOOT_DISK_SIZE="100GB"
