export CUDA_VISIBLE_DEVICES=0
python tools/train.py -c configs/rtdetr/rtdetr_r50vd_6x_coco_fuzzy_detr.yml -r WEIGHT.pth --test-only
