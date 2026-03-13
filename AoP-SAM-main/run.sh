#!/bin/bash

# for a single image
IMAGE_PATH="sample_images/sa_18.jpg"

# for a dataset
input="../dataset/SA_1B/"

# number of samples to run
profile_num=10

# checkpoint directory
checkpoint_dir="./checkpoint/"

# output settings
output="SA_1B_Output/"
appendix="_tiny_figure"

# model type
MODEL_TYPE="vit_t"
CHECKPOINT="./checkpoint/mobile_sam.pt"
DEVICE="cuda:0"

# SAM parameters
CONVERT_TO_RLE=false
POINTS_PER_SIDE=32
POINTS_PER_BATCH=64
PRED_IOU_THRESH=0.88
STABILITY_SCORE_THRESH=0.5
STABILITY_SCORE_OFFSET=1.0
BOX_NMS_THRESH=0.7
CROP_N_LAYERS=0
CROP_NMS_THRESH=0.7
CROP_OVERLAP_RATIO=1
CROP_N_POINTS_DOWNSCALE_FACTOR=1
MIN_MASK_REGION_AREA=0

# AoP-SAM parameters
PROMPT_TYPE="model"
PSF=6
CIT=0.2
SSF=2
PET=1.3

# Run the Python script with command-line arguments
python3 scripts/app.py \
    --model-type "$MODEL_TYPE" \
    --checkpoint "$CHECKPOINT" \
    --device "$DEVICE" \
    --points-per-side $POINTS_PER_SIDE \
    --points-per-batch $POINTS_PER_BATCH \
    --pred-iou-thresh $PRED_IOU_THRESH \
    --stability-score-thresh $STABILITY_SCORE_THRESH \
    --stability-score-offset $STABILITY_SCORE_OFFSET \
    --box-nms-thresh $BOX_NMS_THRESH \
    --crop-n-layers $CROP_N_LAYERS \
    --crop-nms-thresh $CROP_NMS_THRESH \
    --crop-overlap-ratio $CROP_OVERLAP_RATIO \
    --crop-n-points-downscale-factor $CROP_N_POINTS_DOWNSCALE_FACTOR \
    --min-mask-region-area $MIN_MASK_REGION_AREA \
    --prompt_type "$PROMPT_TYPE" \
    --PSF $PSF \
    --CIT $CIT \
    --SSF $SSF \
    --PET $PET \
    --output "$output" \
    --profile_num $profile_num \
    --checkpoint_dir "$checkpoint_dir" \
    --appendix "$appendix" \
    --input "$input" \
    # --convert-to-rle  \  # no image output

    # for a single image
    # --image_path "$IMAGE_PATH" \