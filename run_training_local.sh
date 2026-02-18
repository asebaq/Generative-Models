#!/bin/bash

# Run training locally on Linux (No Slurm)
# Ensure you have installed dependencies from requirements.txt

echo "Starting training locally on Linux..."
source .venv/bin/activate
python /home/asebaq/dev/Generative-Models/DDPM/Imagen_text_pytorch.py

# To run super-resolution training, uncomment the following line:
# python /home/asebaq/dev/Generative-Models/DDPM/Imagen_text_sr_pytorch.py
