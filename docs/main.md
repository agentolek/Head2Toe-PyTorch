# Main Script

main.py is the script for training models and core utility of head2toe module.
It uses terminal interface to run. After the experiment is done results are 
written to _runs_ folder with automatically generated file name.

## Arguments
- *dataset* - One of the allowed dataset names for model training task
- *backbone* - Backbone of the model.
- *model* - Model name or configuration variant.


## Example usage
    python3 -m head2toe.main --dataset cifar --backbone resnet50 --model Finetune

## Implemented values

### Datasets
We included and implemented all 19 training tasks that create VTAB

- cifar
- svhn
- caltech101
- dtd
- oxford_flowers102
- oxford_iiit_pet
- sun397
- resisc45
- eurosat
- patch_camelyon
- diabetic_retinopathy
- clevr_count
- clevr_dist
- dsprites_loc
- dsprites_ori
- smallnorb_azi
- smallnorb_ele
- dmlab
- kitti

### Backbones
- resnet50
- vitB16

### Models
- Finetune
- FinetuneFS
