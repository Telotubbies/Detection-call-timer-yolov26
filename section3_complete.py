#!/usr/bin/env python3
"""Section 3 - Complete augmentation pipeline + visualization"""

import cv2
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import albumentations as A
from pathlib import Path

# Assume these are already defined from previous cells
# CLASS_NAMES = ['Head', 'People', 'Phone']
# MCOLOR = {'Head': 'magenta', 'People': 'cyan', 'Phone': 'yellow'}
# all_data = {...}

# ── Define CCTV Augmentation Pipeline ────────────────────────────────────────
CCTV_AUGMENT = A.Compose(
    [
        # Geometric
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.05, scale_limit=0.1, rotate_limit=10,
            border_mode=cv2.BORDER_CONSTANT, p=0.6
        ),
        A.Affine(shear=(-5, 5), translate_percent=(-0.05, 0.05), p=0.3),
        A.Perspective(scale=(0.02, 0.05), p=0.3),
        A.RandomResizedCrop(size=(640, 640), scale=(0.85, 1.0), ratio=(0.9, 1.1), p=0.4),
        
        # Illumination
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.6),
        A.CLAHE(clip_limit=4.0, tile_grid_size=(8,8), p=0.3),
        A.RandomGamma(gamma_limit=(70, 130), p=0.3),
        A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=20, val_shift_limit=20, p=0.4),
        
        # Blur
        A.OneOf([
            A.MotionBlur(blur_limit=(3, 9)),
            A.GaussianBlur(blur_limit=(3, 7)),
            A.Defocus(radius=(1, 3)),
            A.MedianBlur(blur_limit=5),
        ], p=0.4),
        
        # Noise
        A.OneOf([
            A.GaussNoise(std_range=(0.01, 0.05)),
            A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.3)),
        ], p=0.3),
        
        # Compression
        A.OneOf([
            A.ImageCompression(quality_range=(40, 80)),
            A.Downscale(scale_range=(0.5, 0.9),
                        interpolation_pair={'downscale': cv2.INTER_AREA,
                                            'upscale': cv2.INTER_LINEAR}),
        ], p=0.3),
        
        # Occlusion
        A.CoarseDropout(num_holes_range=(1, 4), hole_height_range=(0.05, 0.15),
                        hole_width_range=(0.05, 0.15), fill=0, p=0.3),
        A.RandomShadow(shadow_roi=(0, 0, 1, 1), num_shadows_limit=(1, 2),
                       shadow_dimension=4, p=0.3),
        A.RandomFog(fog_coef_range=(0.1, 0.3), alpha_coef=0.1, p=0.2),
    ],
    bbox_params=A.BboxParams(
        format='yolo',
        label_fields=['class_labels'],
        min_area=0.0004,
        min_visibility=0.3,
    )
)

print("✅ Augmentation pipeline defined")
print(f"   Transforms: {len(CCTV_AUGMENT.transforms)}")
print(f"   BBox-safe: min_area=0.0004, min_visibility=0.3")
print("\nCopy this code into a new notebook cell and run it!")
