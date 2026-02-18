#!/bin/bash

# Run Evaluation Script
# Uses the local .venv

echo "Starting Evaluation (Zero-Shot Classification & OA)..."
echo "Note: This evaluates existing images against their labels."

/home/asebaq/dev/Generative-Models/.venv/bin/python /home/asebaq/dev/Generative-Models/evaluate_model.py

# To evaluate GENERATED images, change the --images_dir argument:
# /home/asebaq/dev/Generative-Models/.venv/bin/python /home/asebaq/dev/Generative-Models/evaluate_model.py --images_dir /path/to/generated/images
