export CUDA_VISIBLE_DEVICES=0
python tools/infer2.py -c configs/fuzzy_detr/fuzzy_detr_r50vd_6x_coco_fuzzy_detr.yml -r WEIGHT.pth -f FIGURE_DIR
