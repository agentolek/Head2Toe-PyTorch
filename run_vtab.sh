#!/bin/bash

datasets=(
    "cifar"
    "svhn"
    "caltech101"
    "dtd"
    "oxford_flowers102"
    "oxford_iiit_pet"
    "sun397"
    "resisc45"
    "eurosat"
    "patch_camelyon"
    "diabetic_retinopathy"
    "clevr_count"
    "clevr_dist"
    "dsprites_loc"
    "dsprites_ori"
    "smallnorb_azi"
    "smallnorb_ele"
    "dmlab"
    "kitti"
)

models=(
    "Finetune"
    "FinetuneFS"
)

backbones=(
    "resnet50"
    "vitB16"
)

source .venv/bin/activate

# Loop through parameter sets
for dataset in "${datasets[@]}"; do
    for model in "${models[@]}"; do
        for backbone in "${backbones[@]}"; do
            echo "Running with dataset=$dataset, model=$model, backbone=$backbone"
            python3 -m head2toe.main --dataset "$dataset" --backbone "$backbone" --model "$model"
        done
    done
done
