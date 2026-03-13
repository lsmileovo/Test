import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import auc, precision_recall_curve
from PIL import Image
from PIL import __version__
import os
import pandas as pd
from pycocotools.mask import iou, decode
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

def load_files(directory, count):
    files = [f for f in os.listdir(directory) if os.path.isdir(os.path.join(directory, f))]
    sorted_files = sorted(files)
    return sorted_files[:count]

def process_file(selected_file, dir, pred_appendix):
    gt_file = f"../sa_000020/{selected_file}.json"
    pr_file = f"{dir}{selected_file}/{selected_file}{pred_appendix}.json"

    with open(gt_file, 'r') as file:
        gt_data = json.load(file)

    with open(pr_file, 'r') as file:
        pr_data = json.load(file)

    score = 0
    matched = 0
    for i, gt_ann in enumerate(gt_data['annotations']):
        gt_rle = {
            'counts': gt_ann['segmentation']['counts'],
            'size': gt_ann['segmentation']['size']
        }

        best_iou = 0
        best_predict_file = None

        for pr_ann in pr_data:
            pr_rle = {
                'counts': pr_ann['counts'],
                'size': pr_ann['size']
            }

            iou_score = iou([pr_rle], [gt_rle], [0])[0][0]

            if (iou_score > best_iou):
                best_iou = iou_score
                best_predict_file = pr_ann

        if best_predict_file:
            matched += 1
            score += best_iou

    avg_score = score /  len(gt_data['annotations'])  if matched != 0 else 0
    return avg_score, len(gt_data['annotations'])  if matched != 0 else 0

def cal_iou(dir, profile_num, pred_appendix):
    score_sum = 0
    gt_sum = 0

    selected_files = load_files(dir, profile_num)
    results = []

    with ThreadPoolExecutor(max_workers=16) as executor:
        futures = [executor.submit(process_file, selected_file, dir, pred_appendix) for selected_file in selected_files]

        for future in as_completed(futures):
            avg_score, gt = future.result()
            score_sum += avg_score
            gt_sum += gt

    final_score = score_sum / profile_num if gt_sum != 0 else 0
    print(f"Prediction: {pred_appendix}, Score: {final_score}, Total Anntoations: {gt_sum}")
    return pred_appendix, final_score

if __name__=="__main__":
    profile_num = 100
    dir = "./output/SA_1B_output/"
    pred_appendix_list = [
                        # "_sa_h_box_filtering",
                        # "_sa_l_box_filtering",
                        # "_sa_t_box_filtering",
                        
                        "_sa_h_point_filtering",
                        "_sa_l_point_filtering",
                        "_sa_t_point_filtering",
                    ]
    
    for pred_appendix in pred_appendix_list:
        result = cal_iou(
            dir=dir,
            profile_num=profile_num,
            pred_appendix=pred_appendix
        )
