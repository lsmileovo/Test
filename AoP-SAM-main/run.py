import cv2
import os
import matplotlib.pyplot as plt
import numpy as np
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
from segment_anything.utils.amg import *
from segment_anything.utils.show import *
import warnings
import argparse

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

def get_amg_kwargs(params):
    amg_kwargs = {
        "points_per_side": params.points_per_side,
        "points_per_batch": params.points_per_batch,
        "pred_iou_thresh": params.pred_iou_thresh,
        "stability_score_thresh": params.stability_score_thresh,
        "stability_score_offset": params.stability_score_offset,
        "box_nms_thresh": params.box_nms_thresh,
        "crop_n_layers": params.crop_n_layers,
        "crop_nms_thresh": params.crop_nms_thresh,
        "crop_overlap_ratio": params.crop_overlap_ratio,
        "crop_n_points_downscale_factor": params.crop_n_points_downscale_factor,
        "min_mask_region_area": params.min_mask_region_area,
    }
    return {k: v for k, v in amg_kwargs.items() if v is not None}

def main(params):
    print("Loading model...")
    amg_kwargs = get_amg_kwargs(params)
    
    checkpoint_dir = params.checkpoint_dir
    AoP_SAM_path = os.path.join(checkpoint_dir, 'AoP-SAM_checkpoint.pth')
    
    sam = sam_model_registry[params.model_type](
        checkpoint=os.path.join(checkpoint_dir, params.checkpoint),
        device=params.device
    )
    
    if params.model_type == 'vit_t':
        sam = sam.to(device=params.device)
        sam.eval()
    
    output_mode = "coco_rle" if params.convert_to_rle else "binary_mask"
    generator = SamAutomaticMaskGenerator(sam, output_mode=output_mode, **amg_kwargs, AoP_SAM_path=AoP_SAM_path)
    
    image = cv2.imread(params.image_path)
    if image is None:
        print(f"Could not load '{params.image_path}' as an image, skipping...")
        return
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    masks, point_for_image, removed_index = generator.generate(image)

    plt.figure(figsize=(20, 20))
    plt.imshow(image)
    show_anns(False, masks)

    for i in range(len(point_for_image)):
        show_points(point_for_image[i], 1, plt.gca())
    for i in range(len(removed_index)):
        show_points(removed_index[i], 1, plt.gca(), marker_size=100, color='black')
    for i in range(len(masks)):
        point_coords = np.array(masks[i]['point_coords'])
        show_filtered_points(point_coords, plt.gca(), color='orange')
    
    plt.axis('off')      
    plt.show()
    print("Colors represent segmentation results:")
    print("Orange stars for valid prompts.")
    print("Green stars for invalid ones.")
    print("Black stars for ASF-filtered prompts.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", required=True)
    parser.add_argument("--model_type", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--convert_to_rle", type=bool, default=False)
    parser.add_argument("--points_per_side", type=int, default=32)
    parser.add_argument("--points_per_batch", type=int, default=64)
    parser.add_argument("--pred_iou_thresh", type=float, default=0.88)
    parser.add_argument("--stability_score_thresh", type=float, default=0.5)
    parser.add_argument("--stability_score_offset", type=float, default=1.0)
    parser.add_argument("--box_nms_thresh", type=float, default=0.7)
    parser.add_argument("--crop_n_layers", type=int, default=0)
    parser.add_argument("--crop_nms_thresh", type=float, default=0.7)
    parser.add_argument("--crop_overlap_ratio", type=float, default=512/1500)
    parser.add_argument("--crop_n_points_downscale_factor", type=int, default=1)
    parser.add_argument("--min_mask_region_area", type=int, default=0)
    parser.add_argument("--prompt_type", default="model")
    parser.add_argument("--PSF", type=int, default=6)
    parser.add_argument("--CIT", type=float, default=0.2)
    parser.add_argument("--SSF", type=float, default=2)
    parser.add_argument("--PET", type=float, default=1.3)
    
    args = parser.parse_args()
    main(args)
