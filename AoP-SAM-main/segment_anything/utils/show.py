import numpy as np
import torch
import matplotlib.pyplot as plt
import cv2
from . import amg
from typing import Any, Dict, List
import os
import shutil
import json
import glob

def show_anns(noRLE,anns):
    if len(anns) == 0:
        return
    if not noRLE:
        sorted_anns = sorted(anns, key=(lambda x: x['area']), reverse=True)
        ax = plt.gca()
        ax.set_autoscale_on(False)

        img = np.ones((sorted_anns[0]['segmentation'].shape[0], sorted_anns[0]['segmentation'].shape[1], 4))
        img[:,:,3] = 0
        for idx, ann in enumerate(sorted_anns):
            m = ann['segmentation']
            color_mask = amg.get_color(idx%25)
            img[m] = color_mask
        ax.imshow(img)
    else:
        ax = plt.gca()
        ax.set_autoscale_on(False) 
        img = np.ones((anns[0]['segmentation'].shape[0], anns[0]['segmentation'].shape[1], 4))
        img[:,:,3] = 0
        for idx, ann in enumerate(anns):
            m = ann['segmentation']
            color_mask = amg.get_color(idx%25)
            img[m] = color_mask
        ax.imshow(img)
    
def show_mask(mask, ax, random_color=False):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([30/255, 144/255, 255/255, 0.6])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)
    
def show_points(coords, labels, ax, marker_size=175, color='green',linewidth=1.25):
    pos_points = coords[labels==1]
    neg_points = coords[labels==0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color=color, marker='*', s=marker_size, edgecolor='none',linewidth=linewidth )
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', s=marker_size, edgecolor=color, linewidth=1.25)   

def show_filtered_points(coords, ax, marker_size=600, color='green'):
    pos_points = coords
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color=color, marker='*', s=marker_size, edgecolor='white', linewidth=1.25)
    

def show_box(box, ax):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor='green', facecolor=(0,0,0,0), lw=2))
    

def convert_ndarray_to_list(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_ndarray_to_list(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_ndarray_to_list(v) for v in obj]
    else:
        return obj
    
def write_output(args, masks: List[Dict[str, Any]], base: str, output_mode: str, appendix: str, noRLE: bool=False, write_masks=False, write_json=True,cnt=0) -> None:
    save_base = os.path.join(args.output, base)+f'/out{appendix}/'
    if output_mode == "binary_mask":
        # if args.sim_sum:
        #     if cnt == 0:
        #         if os.path.exists(save_base):
        #             shutil.rmtree(save_base)
        #             os.makedirs(save_base, exist_ok=True)
        # else:
        if os.path.exists(save_base):
            shutil.rmtree(save_base)
        os.makedirs(save_base, exist_ok=True)
        write_masks_to_folder(args,masks, save_base, noRLE, write_json)
    elif write_masks == True:
        if os.path.exists(save_base):
            shutil.rmtree(save_base)
        os.makedirs(save_base, exist_ok=True)
        write_masks_to_folder(masks, save_base, noRLE, write_json)  
    else:
        save_file = os.path.join(args.output, base,f"{base}{appendix}.json")
        with open(save_file, "w") as f:
            masks = convert_ndarray_to_list(masks)
            json.dump(masks, f, indent=4)
            
def write_masks_to_folder(args,masks: List[Dict[str, Any]], path: str, noRLE: bool, write_json: bool = True) -> None:
    header = "id,area,bbox_x0,bbox_y0,bbox_w,bbox_h,point_input_x,point_input_y,predicted_iou,stability_score,crop_box_x0,crop_box_y0,crop_box_w,crop_box_h"  # noqa
    metadata = [header]
    # if args.sim_sum:
    #     for i, mask_data in enumerate(masks):
    #         mask = mask_data["segmentation"]
    #         jpg_files = glob.glob(f'{path}/*.png', recursive=False)
    #         num_jpg_files = len(jpg_files)
    #         filename = f"{i+num_jpg_files-1}.png"
    #         cv2.imwrite(os.path.join(path, filename), mask * 255)
    #         if write_json:
    #             if noRLE:
    #                 mask_metadata = [
    #                 str(i),
    #                 # str(mask_data["area"]),
    #                 *[str(x) for x in mask_data["bbox"]],
    #                 *[str(x) for x in mask_data["point_coords"][0]],
    #                 str(mask_data["predicted_iou"]),
    #                 str(mask_data["stability_score"]),
    #                 *[str(x) for x in mask_data["crop_box"]],
    #             ]
    #             else:
    #                 mask_metadata = [
    #                     str(i),
    #                     str(mask_data["area"]),
    #                     *[str(x) for x in mask_data["bbox"]],
    #                     *[str(x) for x in mask_data["point_coords"][0]],
    #                     str(mask_data["predicted_iou"]),
    #                     str(mask_data["stability_score"]),
    #                     *[str(x) for x in mask_data["crop_box"]],
    #                 ]
    #             row = ",".join(mask_metadata)
    #             metadata.append(row)
    #     metadata_path = os.path.join(path, "metadata.csv")
    #     if write_json:
    #         with open(metadata_path, "w") as f:
    #             f.write("\n".join(metadata))
    # else:
    for i, mask_data in enumerate(masks):
        mask = mask_data["segmentation"]
        filename = f"{i}.png"
        cv2.imwrite(os.path.join(path, filename), mask * 255)
        if write_json:
            if noRLE:
                mask_metadata = [
                str(i),
                # str(mask_data["area"]),
                *[str(x) for x in mask_data["bbox"]],
                *[str(x) for x in mask_data["point_coords"][0]],
                str(mask_data["predicted_iou"]),
                str(mask_data["stability_score"]),
                *[str(x) for x in mask_data["crop_box"]],
            ]
            else:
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
    if write_json:
        with open(metadata_path, "w") as f:
            f.write("\n".join(metadata))
    return