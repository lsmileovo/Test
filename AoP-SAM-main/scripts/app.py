# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import cv2  # type: ignore

from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

import argparse
import json
import os
from typing import Any, Dict, List
import time
from segment_anything.utils.amg import *
from segment_anything.utils.show import *

from datetime import datetime
def sort_by_num(path):
    if args.output == "./LVIS_output/":
        num = int(path.split("/")[-1].split(".")[0])
    else:
        num = int(path.split("_")[-1].split(".")[0])
    return num

parser = argparse.ArgumentParser(
    description=(
        "Runs automatic mask generation on an input image or directory of images, "
        "and outputs masks as either PNGs or COCO-style RLEs. Requires open-cv, "
        "as well as pycocotools if saving in RLE format."
    )
)

parser.add_argument(
    "--input",
    type=str,
    required=True,
    help="Path to either a single input image or folder of images.",
)

parser.add_argument(
    "--output",
    type=str,
    required=True,
    help=(
        "Path to the directory where masks will be output. Output will be either a folder "
        "of PNGs per image or a single json with COCO-style masks."
    ),
)

parser.add_argument(
    "--model-type",
    type=str,
    required=True,
    help="The type of model to load, in ['default', 'vit_h', 'vit_l', 'vit_b']",
)

parser.add_argument(
    "--checkpoint",
    type=str,
    required=True,
    help="The path to the SAM checkpoint to use for mask generation.",
)

parser.add_argument("--device", type=str, default="cuda", help="The device to run generation on.")

parser.add_argument(
    "--convert-to-rle",
    action="store_true",
    help=(
        "Save masks as COCO RLEs in a single json instead of as a folder of PNGs. "
        "Requires pycocotools."
    ),
)

amg_settings = parser.add_argument_group("AMG Settings")

amg_settings.add_argument(
    "--points-per-side",
    type=int,
    default=None,
    help="Generate masks by sampling a grid over the image with this many points to a side.",
)

amg_settings.add_argument(
    "--points-per-batch",
    type=int,
    default=None,
    help="How many input points to process simultaneously in one batch.",
)

amg_settings.add_argument(
    "--pred-iou-thresh",
    type=float,
    default=None,
    help="Exclude masks with a predicted score from the model that is lower than this threshold.",
)

amg_settings.add_argument(
    "--stability-score-thresh",
    type=float,
    default=None,
    help="Exclude masks with a stability score lower than this threshold.",
)

amg_settings.add_argument(
    "--stability-score-offset",
    type=float,
    default=None,
    help="Larger values perturb the mask more when measuring stability score.",
)

amg_settings.add_argument(
    "--box-nms-thresh",
    type=float,
    default=None,
    help="The overlap threshold for excluding a duplicate mask.",
)

amg_settings.add_argument(
    "--crop-n-layers",
    type=int,
    default=None,
    help=(
        "If >0, mask generation is run on smaller crops of the image to generate more masks. "
        "The value sets how many different scales to crop at."
    ),
)

amg_settings.add_argument(
    "--crop-nms-thresh",
    type=float,
    default=None,
    help="The overlap threshold for excluding duplicate masks across different crops.",
)

amg_settings.add_argument(
    "--crop-overlap-ratio",
    type=int,
    default=None,
    help="Larger numbers mean image crops will overlap more.",
)

amg_settings.add_argument(
    "--crop-n-points-downscale-factor",
    type=int,
    default=None,
    help="The number of points-per-side in each layer of crop is reduced by this factor.",
)

amg_settings.add_argument(
    "--min-mask-region-area",
    type=int,
    default=None,
    help=(
        "Disconnected mask regions or holes with area smaller than this value "
        "in pixels are removed by postprocessing."
    ),
)
amg_settings.add_argument(
    "--profile_num", type=int, default=1, help="Number of images to profile"
)
amg_settings.add_argument(
    "--appendix", type=str, default="", help="Name appendix of images generated"
)
amg_settings.add_argument(
    "--prompt_type", type=str, default="grid", help="Type of prompt"
)
amg_settings.add_argument(
    "--PSF", type=int, default=10, help="Prompt Spacing Factor"
)
amg_settings.add_argument(
    "--CIT", type=float, default=0.5, help="Confidence Intensity Threshold"
)
amg_settings.add_argument(
    "--SSF", type=int, default=3, help="Sampling Smoothing Factor"
)
amg_settings.add_argument(
    "--PET", type=float, default=None, help="Threshold for Prompt Elimination"
)
amg_settings.add_argument(
    "--early_filtering", action="store_true", help="early_filtering"
)
amg_settings.add_argument(
    "--checkpoint_dir", type=str, default="", help="Number of images to profile"
)


def write_masks_to_folder(masks: List[Dict[str, Any]], path: str, appendix: str) -> None:
    header = "id,area,bbox_x0,bbox_y0,bbox_w,bbox_h,point_input_x,point_input_y,predicted_iou,stability_score,crop_box_x0,crop_box_y0,crop_box_w,crop_box_h"  # noqa
    metadata = [header]
    for i, mask_data in enumerate(masks):
        mask = mask_data["segmentation"]
        filename = f"{i}_{appendix}.png"
        cv2.imwrite(os.path.join(path, filename), mask * 255)
        mask_metadata = [
            str(i),
            str(mask_data["area"]),
            *[str(x) for x in mask_data["bbox"]],
            *[str(x) for x in mask_data["point_coords"][0]],
            str(mask_data["predicted_iou"]),
            str(mask_data["stability_score"]),
            *[str(x) for x in mask_data["crop_box"]],
        ]
        row = ",".join(mask_metadata)
        metadata.append(row)
    metadata_path = os.path.join(path, "metadata.csv")
    with open(metadata_path, "w") as f:
        f.write("\n".join(metadata))

    return


def get_amg_kwargs(args,AoP_SAM_path):
    amg_kwargs = {
        "points_per_side": args.points_per_side,
        "points_per_batch": args.points_per_batch,
        "pred_iou_thresh": args.pred_iou_thresh,
        "stability_score_thresh": args.stability_score_thresh,
        "stability_score_offset": args.stability_score_offset,
        "box_nms_thresh": args.box_nms_thresh,
        "crop_n_layers": args.crop_n_layers,
        "crop_nms_thresh": args.crop_nms_thresh,
        "crop_overlap_ratio": args.crop_overlap_ratio,
        "crop_n_points_downscale_factor": args.crop_n_points_downscale_factor,
        "min_mask_region_area": args.min_mask_region_area,
        "prompt_type": args.prompt_type,
        "PSF": args.PSF,
        "CIT": args.CIT,
        "SSF": args.SSF,
        "PET": args.PET,
        "AoP_SAM_path": AoP_SAM_path,
    }
    amg_kwargs = {k: v for k, v in amg_kwargs.items() if v is not None}
    return amg_kwargs


def main(args: argparse.Namespace,data_file_path) -> None:
    print("Loading model...")
    sam = sam_model_registry[args.model_type](checkpoint=args.checkpoint,
                                              device=args.device)
    if args.model_type == 'vit_t':
        sam = sam.to(device=args.device)
        sam.eval()
    else:
        _ = sam.to(device=args.device)
    output_mode = "coco_rle" if args.convert_to_rle else "binary_mask"
    checkpoint_dir = args.checkpoint_dir  # Define your checkpoint directory
    AoP_SAM_path =  os.path.join(checkpoint_dir, 'AoP-SAM_checkpoint.pth')
    amg_kwargs = get_amg_kwargs(args,AoP_SAM_path)
    generator = SamAutomaticMaskGenerator(
        sam, 
        output_mode=output_mode, 
        **amg_kwargs,
    )


    if not os.path.isdir(args.input):
        targets = [args.input]
    else:
        targets = [
            f for f in os.listdir(args.input) if not os.path.isdir(os.path.join(args.input, f))
        ]
        targets = [os.path.join(args.input, f) for f in targets]
    sorted_targets = sorted(targets, key=sort_by_num)
    # sorted_targets = targets

    os.makedirs(args.output, exist_ok=True)
    args_to_save = vars(args)
    save_args(args_to_save) 
    init_json(f'./Measurements/Prompts/prompt{get_args().appendix}.json')
    num = 0
    profile_num  = args.profile_num
    appendix = args.appendix
    total_prompts = 0
    start_time = time.time()
    for t in sorted_targets:
        if t.endswith(".json"):
            continue
        if num == profile_num:
            break
        # skip the image
        if ('COCO_val2014_000000000692' in t):
            num += 1
            continue
        else:
            num += 1
            print(num)
        print(f"Processing '{t}'...")
        base = os.path.basename(t)
        base = os.path.splitext(base)[0]
        save_basename(base)
        save_base = os.path.join(args.output, base)
        image = cv2.imread(t)   
        if image is None:
            print(f"Could not load '{t}' as an image, skipping...")
            continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        start_time_single = time.time()

        masks,point_for_image,removed_index = generator.generate(image)
        print(f"Time taken: {time.time() - start_time_single:.2f}s")

        os.makedirs(save_base +f'/out{appendix}/{base}', exist_ok=True)
        write_output(args,masks, base, output_mode,appendix)
        save_data({"final_points":len(masks)}, base)
        if output_mode == "binary_mask":
            # os.makedirs(save_base, exist_ok=False)
            # write_masks_to_folder(masks, save_base, appendix)

            plt.figure(figsize=(20,20))
            plt.imshow(image)
            show_anns(False,masks)

            # To show the points removed in the final image
            # for i in range(len(point_for_image)):
            #     labels = 1
            #     show_points( point_for_image[i], labels, plt.gca())
            # for i in range(len(removed_index)):
            #     labels = 1
            #     show_points( removed_index[i], labels, plt.gca(), marker_size=100, color='black')
            # for i in range(len(masks)):
            #     point_coords = np.array(masks[i]['point_coords'])
            #     # point_coords = np.array([[int(point_coords[0][0]/1024*image.shape[0]),int(point_coords[0][1]/1024*image.shape[1])]])
            #     show_filtered_points(point_coords, plt.gca(),color='orange')
            
            # plt.axis('off')
            # plt.savefig(f'{save_base}/out_{base}{appendix}_point.png', bbox_inches='tight', pad_inches=0)
            # plt.close()
            # plt.figure(figsize=(20,20))
            # plt.imshow(image)
            # show_anns(False,masks)

            # To show the final image with masks
            for i in range(len(masks)):
                point_coords = np.array(masks[i]['point_coords'])
                show_filtered_points(point_coords, plt.gca(),color='orange')
            
            plt.axis('off')
            plt.savefig(f'{save_base}/out_{base}{appendix}_final.png', bbox_inches='tight', pad_inches=0)
            if not os.path.isfile(f'{save_base}/{base}.jpg'):
                shutil.copy(t, f'{save_base}/{base}.jpg')               
            plt.close()
        elif (output_mode == 'uncompressed_rle'):
            for i in range(len(masks)):
                masks[i]["segmentation"] = amg.rle_to_mask(masks[i]['segmentation'])

            write_output(args,masks, base, output_mode,appendix,False,write_masks=True)
            plt.figure(figsize=(20,20))
            plt.imshow(image)
            show_anns(False,masks)
            plt.axis('off')
            plt.savefig(f'{save_base}/out_{base}{appendix}.png', bbox_inches='tight', pad_inches=0)
            if not os.path.isfile(f'{save_base}/{base}.jpg'):
                shutil.copy(t, f'{save_base}/{base}.jpg')               
            plt.close()
        total_prompts += len(point_for_image)
        
    print(f"removed total is {get_removed()},ratio is {get_removed()/total_prompts}")

    removal_ratio = get_removed()/total_prompts
    total_time = time.time() - start_time 
    data_file_path = data_file_path.replace(".txt",f"{appendix}.txt")
    os.makedirs(os.path.dirname(data_file_path), exist_ok=True)
    file_mode = 'a' if os.path.exists(data_file_path) else 'w'
    with open(data_file_path, file_mode) as file:
        file.write(f'Args: {get_args()}\n')

        file.write(f"for {appendix}, removed prompts total is {get_removed()}, ratio is {removal_ratio:.5f}\n")
        file.write(f"for {appendix}, total number of masks are {get_masks()}\n")
        file.write(f"for {appendix}, total number of iterations are {get_itr()}\n")
        file.write(f"average of prompting is {get_prompting_time()/args.profile_num:.4f}\n")
        file.write(f"average prompt memory usage is {get_prompt_avg_mem()/ args.profile_num / (1024 ** 2):.2f} MB\n")
        file.write(f"peak prompt memory usage is {get_prompt_peak_mem()/ args.profile_num / (1024 ** 2):.2f} MB\n")
        file.write(f"average mask memory usage is {get_mask_avg_mem()/ args.profile_num / (1024 ** 2):.2f} MB\n")
        file.write(f"peak mask memory usage is {get_mask_peak_mem()/ args.profile_num / (1024 ** 2):.2f} MB\n")
        file.write(f"Elapsed Time: {total_time:.4f} seconds\n")

    print("Done!")


if __name__ == "__main__":
    args = parser.parse_args()

    current_time = datetime.now().strftime("%m-%d %H:%M")
    data_file_path = f"./Measurements/ResultData/{current_time}.txt"
    main(args,data_file_path)
