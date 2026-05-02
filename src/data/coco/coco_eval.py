# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
COCO evaluator that works in distributed mode.

Mostly copy-paste from https://github.com/pytorch/vision/blob/edfd5a7/references/detection/coco_eval.py
The difference is that there is less copy-pasting from pycocotools
in the end of the file, as python3 can suppress prints with contextlib
"""
import os
import contextlib
import copy
import numpy as np
import torch

from pycocotools.cocoeval import COCOeval
from pycocotools.coco import COCO
import pycocotools.mask as mask_util

from src.misc import dist


__all__ = ['CocoEvaluator',]


class CocoEvaluator(object):
    def __init__(self, coco_gt, iou_types):
        assert isinstance(iou_types, (list, tuple))
        coco_gt = copy.deepcopy(coco_gt)
        self.coco_gt = coco_gt
        
        # print("coco_gt: ", coco_gt)

        self.iou_types = iou_types
        self.coco_eval = {}
        # print(iou_types)
        for iou_type in iou_types:
            self.coco_eval[iou_type] = COCOeval(coco_gt, iouType=iou_type)

        self.img_ids = []
        self.eval_imgs = {k: [] for k in iou_types}

    def update(self, predictions):
        img_ids = list(np.unique(list(predictions.keys())))
        self.img_ids.extend(img_ids)

        for iou_type in self.iou_types:
            results = self.prepare(predictions, iou_type)

            # suppress pycocotools prints
            with open(os.devnull, 'w') as devnull:
                with contextlib.redirect_stdout(devnull):
                    coco_dt = COCO.loadRes(self.coco_gt, results) if results else COCO()
            
            coco_eval = self.coco_eval[iou_type]
            
            coco_eval.cocoDt = coco_dt
            
            # print("len: ", len(coco_dt.loadAnns(coco_dt.getAnnIds())))
            # for det in coco_dt.loadAnns(coco_dt.getAnnIds()):
            #     area = det['area']
            #     confidence = det['score']
                # print("area: ", area)
                # print("confidence: ", confidence)
                
            coco_eval.params.imgIds = list(img_ids)
            img_ids, eval_imgs = evaluate(coco_eval)

            self.eval_imgs[iou_type].append(eval_imgs)

    def synchronize_between_processes(self):
        for iou_type in self.iou_types:
            self.eval_imgs[iou_type] = np.concatenate(self.eval_imgs[iou_type], 2)
            create_common_coco_eval(self.coco_eval[iou_type], self.img_ids, self.eval_imgs[iou_type])

    def accumulate(self):
        for coco_eval in self.coco_eval.values():
            coco_eval.accumulate()

    def summarize(self):
        for iou_type, coco_eval in self.coco_eval.items():
            print("IoU metric: {}".format(iou_type))
            coco_eval.summarize()

    def prepare(self, predictions, iou_type):
        if iou_type == "bbox":
            return self.prepare_for_coco_detection(predictions)
        elif iou_type == "segm":
            return self.prepare_for_coco_segmentation(predictions)
        elif iou_type == "keypoints":
            return self.prepare_for_coco_keypoint(predictions)
        else:
            raise ValueError("Unknown iou type {}".format(iou_type))

    def prepare_for_coco_detection(self, predictions):
        # print("predictions: ", predictions)
        coco_results = []
        for original_id, prediction in predictions.items():
            if len(prediction) == 0:
                continue

            boxes = prediction["boxes"]
            boxes = convert_to_xywh(boxes).tolist()
            scores = prediction["scores"].tolist()
            labels = prediction["labels"].tolist()

            coco_results.extend(
                [
                    {
                        "image_id": original_id,
                        "category_id": labels[k],
                        "bbox": box,
                        "score": scores[k],
                    }
                    for k, box in enumerate(boxes)
                ]
            )
        # print(coco_results[2000])
        return coco_results

    def prepare_for_coco_segmentation(self, predictions):
        coco_results = []
        for original_id, prediction in predictions.items():
            if len(prediction) == 0:
                continue

            scores = prediction["scores"]
            labels = prediction["labels"]
            masks = prediction["masks"]

            masks = masks > 0.5

            scores = prediction["scores"].tolist()
            labels = prediction["labels"].tolist()

            rles = [
                mask_util.encode(np.array(mask[0, :, :, np.newaxis], dtype=np.uint8, order="F"))[0]
                for mask in masks
            ]
            for rle in rles:
                rle["counts"] = rle["counts"].decode("utf-8")

            coco_results.extend(
                [
                    {
                        "image_id": original_id,
                        "category_id": labels[k],
                        "segmentation": rle,
                        "score": scores[k],
                    }
                    for k, rle in enumerate(rles)
                ]
            )
        return coco_results

    def prepare_for_coco_keypoint(self, predictions):
        coco_results = []
        for original_id, prediction in predictions.items():
            if len(prediction) == 0:
                continue

            boxes = prediction["boxes"]
            boxes = convert_to_xywh(boxes).tolist()
            scores = prediction["scores"].tolist()
            labels = prediction["labels"].tolist()
            keypoints = prediction["keypoints"]
            keypoints = keypoints.flatten(start_dim=1).tolist()

            coco_results.extend(
                [
                    {
                        "image_id": original_id,
                        "category_id": labels[k],
                        'keypoints': keypoint,
                        "score": scores[k],
                    }
                    for k, keypoint in enumerate(keypoints)
                ]
            )
            
        return coco_results


def convert_to_xywh(boxes):
    xmin, ymin, xmax, ymax = boxes.unbind(1)
    return torch.stack((xmin, ymin, xmax - xmin, ymax - ymin), dim=1)


def merge(img_ids, eval_imgs):
    all_img_ids = dist.all_gather(img_ids)
    all_eval_imgs = dist.all_gather(eval_imgs)

    merged_img_ids = []
    for p in all_img_ids:
        merged_img_ids.extend(p)

    merged_eval_imgs = []
    for p in all_eval_imgs:
        merged_eval_imgs.append(p)

    merged_img_ids = np.array(merged_img_ids)
    merged_eval_imgs = np.concatenate(merged_eval_imgs, 2)

    # keep only unique (and in sorted order) images
    merged_img_ids, idx = np.unique(merged_img_ids, return_index=True)
    merged_eval_imgs = merged_eval_imgs[..., idx]

    return merged_img_ids, merged_eval_imgs


def create_common_coco_eval(coco_eval, img_ids, eval_imgs):
    img_ids, eval_imgs = merge(img_ids, eval_imgs)
    
    # print("img_ids: ", img_ids.shape)
    # print("eval_imgs: ", eval_imgs.shape)
    img_ids = list(img_ids)
    eval_imgs = list(eval_imgs.flatten())


    # print(eval_imgs)
    # print(len(eval_imgs))
        
    coco_eval.evalImgs = eval_imgs
    coco_eval.params.imgIds = img_ids
    coco_eval._paramsEval = copy.deepcopy(coco_eval.params)



# import matplotlib.pyplot as plt
# import os
# import copy

# # def create_common_coco_eval(coco_eval, img_ids, eval_imgs, output_dir='output/fuzzy_detr_r50vd_6x_coco_figure'):
# #     img_ids, eval_imgs = merge(img_ids, eval_imgs)
    
# #     img_ids = list(img_ids)
# #     eval_imgs = list(eval_imgs.flatten())

# #     coco_eval.evalImgs = eval_imgs
# #     coco_eval.params.imgIds = img_ids
# #     coco_eval._paramsEval = copy.deepcopy(coco_eval.params)

# #     # Initialize the dictionaries to store statistics
# #     object_sizes = {"small": 0, "medium": 0, "large": 0}
# #     confidence_bins = {i: {"small": 0, "medium": 0, "large": 0, "total": 0} for i in range(10)}
    

# #     # Loop through evalImgs to extract necessary info
# #     for eval_img in eval_imgs:
# #         if eval_img is None:
# #             print("Warning: Found None in eval_imgs")
# #         else:
# #             # image_id = eval_img['image_id']
# #             # category_id = eval_img['category_id']
# #             dt_scores = eval_img['dtScores']  # Detection scores
# #             # dt_ids = eval_img['dtIds']  # Detection IDs
# #             # dt_matches = eval_img['dtMatches']  # Matches between ground truth and detections
# #             dt_areas = eval_img['aRng']  # Area range of detected objects (e.g., [min_area, max_area])

# #             # Extract min and max area from aRng
# #             min_area, max_area = dt_areas

# #             # Classify object size based on area range
# #             if max_area <= 32**2:  # Small: less than 1024
# #                 size_category = "small"
# #                 object_sizes["small"] += 1
# #             elif max_area <= 96**2:  # Medium: between 1024 and 9216
# #                 size_category = "medium"
# #                 object_sizes["medium"] += 1
# #             else:  # Large: greater than 9216
# #                 size_category = "large"
# #                 object_sizes["large"] += 1

# #             # Count confidence in bins for small, medium, and large objects
# #             for score in dt_scores:
# #                 # print(confidence_bins)
# #                 bin_index = int(score * 10)  # Binning score into 10 bins from 0.0 to 1.0
# #                 confidence_bins[bin_index][size_category] += 1
# #                 confidence_bins[bin_index]["total"] += 1

# #     # Save the results
# #     save_results(object_sizes, confidence_bins, output_dir)

# #     # Return the final statistics
# #     return object_sizes, confidence_bins, coco_eval

# def create_common_coco_eval(coco_eval, img_ids, eval_imgs, output_dir='output/fuzzy_detr_r50vd_6x_coco_figure'):
#     img_ids, eval_imgs = merge(img_ids, eval_imgs)
    
#     img_ids = list(img_ids)
#     eval_imgs = list(eval_imgs.flatten())

#     coco_eval.evalImgs = eval_imgs
#     coco_eval.params.imgIds = img_ids
#     coco_eval._paramsEval = copy.deepcopy(coco_eval.params)

#     # Initialize the dictionaries to store statistics
#     object_sizes = {"small": 0, "medium": 0, "large": 0}
#     confidence_bins = {i: {"small": 0, "medium": 0, "large": 0, "total": 0} for i in range(10)}

#     # iou_thresholds = [i / 100 for i in range(50, 100, 5)]  # IoU thresholds from 0.5 to 0.95
#     iou_thresholds = [0.5]
    
#     # Loop through evalImgs to extract necessary info
#     for eval_img in eval_imgs:
#         if eval_img is None:
#             print("Warning: Found None in eval_imgs")
#         else:
#             dt_scores = eval_img['dtScores']  # Detection scores
#             dt_matches = eval_img['dtMatches']  # Matches between ground truth and detections
#             gt_matches = eval_img['gtMatches']  # Ground truth matches
#             dt_areas = eval_img['aRng']  # Area range of detected objects (e.g., [min_area, max_area])
#             gt_ignore = eval_img['gtIgnore']  # Ignore flag for ground truth
#             dt_ignore = eval_img['dtIgnore']  # Ignore flag for detections

#             # Extract min and max area from aRng
#             min_area, max_area = dt_areas

#             # Initialize lists for matched detections
#             matched_dt_scores = []
#             matched_dt_areas = []
            
#             # Loop through each detection and check if it matches ground truth
#             for i in range(len(dt_scores)):
#                 for j, iou_threshold in enumerate(iou_thresholds):
#                     # j=5
#                     # Check if detection matches ground truth at this IoU threshold
#                     # print("i", i)
#                     # print("j", j)
#                     # print("dt_matches[0]: ", dt_matches[0])
#                     # print("dt_matches[i][0]: ", dt_matches[i][0])
#                     # print("dt_ignore[i][0]", dt_ignore[i][0])
#                     if dt_matches[j][i] != 0 and dt_ignore[j][i] == True:  # If this detection matches with a ground truth (i.e., not 0)
#                         matched_dt_scores.append(dt_scores[i])
#                         matched_dt_areas.append(max_area)  # Use max_area for classification

#                     # # If detection is not in range, ignore it
#                     # if dt_ignore[i] or (min_area > max_area):
#                     #     continue

#             # Classify object size based on area range for matched objects
#             for area in matched_dt_areas:
#                 if area <= 32**2:  # Small: less than 1024
#                     size_category = "small"
#                     object_sizes["small"] += 1
#                 elif area <= 96**2:  # Medium: between 1024 and 9216
#                     size_category = "medium"
#                     object_sizes["medium"] += 1
#                 else:  # Large: greater than 9216
#                     size_category = "large"
#                     object_sizes["large"] += 1

#             # Count confidence in bins for matched objects only
#             for score in matched_dt_scores:
#                 bin_index = int(score * 10)  # Binning score into 10 bins from 0.0 to 1.0
#                 confidence_bins[bin_index][size_category] += 1
#                 confidence_bins[bin_index]["total"] += 1

#     # Save the results
#     save_results(object_sizes, confidence_bins, output_dir)

#     # Return the final statistics
#     return object_sizes, confidence_bins, coco_eval



# def save_results(object_sizes, confidence_bins, output_dir):
#     # Save object sizes
#     with open(os.path.join(output_dir, "object_sizes.txt"), "w") as f:
#         f.write(f"Small: {object_sizes['small']}\n")
#         f.write(f"Medium: {object_sizes['medium']}\n")
#         f.write(f"Large: {object_sizes['large']}\n")

#     # Save confidence bins
#     with open(os.path.join(output_dir, "confidence_bins.txt"), "w") as f:
#         for bin_index in range(10):
#             f.write(f"Bin {bin_index / 10:.1f} - Small: {confidence_bins[bin_index]['small']}, "
#                     f"Medium: {confidence_bins[bin_index]['medium']}, Large: {confidence_bins[bin_index]['large']}, "
#                     f"Total: {confidence_bins[bin_index]['total']}\n")

#     # Plot histograms for each size category and total
#     plot_histograms(confidence_bins, output_dir)


# def plot_histograms(confidence_bins, output_dir):
#     # x-axis values: [0, 0.1, 0.2, ..., 1]
#     bin_edges = np.arange(0, 1.1, 0.1)

#     # Prepare data for plotting
#     small_counts = [confidence_bins[i]["small"] for i in range(10)]
#     medium_counts = [confidence_bins[i]["medium"] for i in range(10)]
#     large_counts = [confidence_bins[i]["large"] for i in range(10)]
#     total_counts = [confidence_bins[i]["total"] for i in range(10)]

#     # Monet-inspired color scheme (pastels)
#     colors = ['#A7C7E7', '#B2D8C6', '#F1C6D1', '#F1B6A0', '#D0B2E6']

#     # Plot histograms
#     plt.figure(figsize=(10, 6))

#     # Plot stacked bars for small, medium, and large counts
#     plt.bar(bin_edges[:-1], small_counts, width=0.08, label="Small", align='edge', color=colors[0], alpha=0.8)
#     plt.bar(bin_edges[:-1], medium_counts, width=0.08, label="Medium", align='edge', bottom=small_counts, color=colors[1], alpha=0.8)
#     plt.bar(bin_edges[:-1], large_counts, width=0.08, label="Large", align='edge', 
#              bottom=np.array(small_counts)+np.array(medium_counts), color=colors[2], alpha=0.8)

#     # Add grid for better visualization
#     plt.grid(True, linestyle='--', color='gray', alpha=0.5)

#     # Set labels, title, and legend
#     plt.xlabel("Confidence", fontsize=12, color='#4F4F4F')
#     plt.ylabel("Count", fontsize=12, color='#4F4F4F')
#     plt.title("Object Size Distribution by Confidence", fontsize=14, weight='bold', color='#4F4F4F')
#     plt.legend()

#     # Set the background color for the plot area
#     plt.gca().set_facecolor('#F9F9F9')  # Light gray background

#     # Adjust the layout to fit everything
#     plt.tight_layout()

#     # Save the plot
#     plt.savefig(os.path.join(output_dir, "confidence_histogram.png"))
#     plt.close()

#################################################################
# From pycocotools, just removed the prints and fixed
# a Python3 bug about unicode not defined
#################################################################


# import io
# from contextlib import redirect_stdout
# def evaluate(imgs):
#     with redirect_stdout(io.StringIO()):
#         imgs.evaluate()
#     return imgs.params.imgIds, np.asarray(imgs.evalImgs).reshape(-1, len(imgs.params.areaRng), len(imgs.params.imgIds))


def evaluate(self):
    '''
    Run per image evaluation on given images and store results (a list of dict) in self.evalImgs
    :return: None
    '''
    # tic = time.time()
    # print('Running per image evaluation...')
    p = self.params
    # add backward compatibility if useSegm is specified in params
    if p.useSegm is not None:
        p.iouType = 'segm' if p.useSegm == 1 else 'bbox'
        print('useSegm (deprecated) is not None. Running {} evaluation'.format(p.iouType))
    # print('Evaluate annotation type *{}*'.format(p.iouType))
    p.imgIds = list(np.unique(p.imgIds))
    if p.useCats:
        p.catIds = list(np.unique(p.catIds))
    p.maxDets = sorted(p.maxDets)
    self.params = p

    self._prepare()
    # loop through images, area range, max detection number
    catIds = p.catIds if p.useCats else [-1]

    if p.iouType == 'segm' or p.iouType == 'bbox':
        computeIoU = self.computeIoU
    elif p.iouType == 'keypoints':
        computeIoU = self.computeOks
    self.ious = {
        (imgId, catId): computeIoU(imgId, catId)
        for imgId in p.imgIds
        for catId in catIds}
    
    evaluateImg = self.evaluateImg
    maxDet = p.maxDets[-1]
    evalImgs = [
        evaluateImg(imgId, catId, areaRng, maxDet)
        for catId in catIds
        for areaRng in p.areaRng
        for imgId in p.imgIds
    ]
    # this is NOT in the pycocotools code, but could be done outside
    evalImgs = np.asarray(evalImgs).reshape(len(catIds), len(p.areaRng), len(p.imgIds))
    # print(evalImgs)
    # print(len(evalImgs['dtScores']))
    # print(evalImgs.shape)
    
    self._paramsEval = copy.deepcopy(self.params)
    # toc = time.time()
    # print('DONE (t={:0.2f}s).'.format(toc-tic))
    return p.imgIds, evalImgs

#################################################################
# end of straight copy from pycocotools, just removing the prints
#################################################################

