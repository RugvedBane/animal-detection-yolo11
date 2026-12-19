# Animal Detection and Segmentation using YOLO11

An animal detection and segmentation project built with [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) and OpenCV. It includes a YOLO11n model fine-tuned on an animal detection dataset sourced from Roboflow, along with separate demonstrations using pretrained YOLO11 detection and segmentation models.

> **Project Background:** Initially developed during the final week of my AI Engineer Internship at Nirikshan AI and later extended independently by fine-tuning the YOLO11n model on an animal detection dataset from Roboflow.

## Overview

The project covers three workflows:

- **Fine-tuned Object Detection:** YOLO11n fine-tuned to detect 12 animal classes.
- **Pretrained Object Detection:** YOLO11n pretrained weights used for additional image and video demonstrations.
- **Instance Segmentation:** Pretrained YOLO11n-seg weights used to generate segmentation masks.

The fine-tuned detection model and pretrained models are separate. Results are labelled accordingly.

## Fine-Tuned Detection Model

The YOLO11n model was fine-tuned on an animal detection dataset sourced from **Roboflow**.

### Dataset

- **Platform:** [Roboflow](https://roboflow.com/)
- **Workspace:** `animal-detection-using-yolov8`
- **Dataset project:** `animal-detection-using-yolov8`
- **Version:** 6
- **Export format:** YOLOv11

| Split | Images |
|---|---:|
| Train | 3,669 |
| Validation | 533 |
| Test | 1,042 |
| **Total** | **5,244** |

### Dataset Classes

1. Bird
2. Buffalo
3. Cat
4. Cow
5. Dog
6. Elephant
7. Monkey
8. Mouse
9. Panda
10. Rabbit
11. Snake
12. Tiger

### Training Details

| Detail | Value |
|---|---:|
| Model | YOLO11n |
| Training epochs | 50 |
| Training hardware | NVIDIA Tesla T4 |

### Evaluation Metrics

| Metric | Result |
|---|---:|
| Precision | 92.23% |
| Recall | 86.71% |
| mAP@50 | 90.48% |
| mAP@50-95 | 72.29% |

*These are the evaluation metrics recorded for the fine-tuning run.*

### Detection Results

The following examples were generated using the fine-tuned YOLO11n checkpoint.

| Cow | Dog |
|---|---|
| ![Cow](images/custom_model/output_image_cow.jpg) | ![Dog](images/custom_model/output_image_dog.jpg) |

| Monkey | Panda |
|---|---|
| ![Monkey](images/custom_model/output_image_monkey.jpg) | ![Panda](images/custom_model/output_image_panda.jpg) |

| Snake | Tiger |
|---|---|
| ![Snake](images/custom_model/output_image_snake.jpg) | ![Tiger](images/custom_model/output_image_tiger.jpg) |

## Pretrained YOLO11 Detection Examples

These additional examples were generated using the **pretrained YOLO11 detection model**, not the fine-tuned 12-class checkpoint.

| Elephant | Bear |
|---|---|
| ![Elephant](images/pretrained_model/otuput_image_elephant.jpg) | ![Bear](images/pretrained_model/output_image_bear.jpg) |

| Dog | Zebra |
|---|---|
| ![Dog](images/pretrained_model/output_image_dog.jpg) | ![Zebra](images/pretrained_model/output_image_zebra.jpg) |

## Instance Segmentation

The segmentation implementation uses the pretrained `yolo11n-seg.pt` model.

Features:
- Instance segmentation on images.
- Frame-by-frame segmentation on videos.
- Visualization of segmentation masks and bounding boxes.
- Saving annotated image and video outputs.

This model is separate from the fine-tuned detection checkpoint.

## Tech Stack

- Python
- Ultralytics YOLO11
- OpenCV
- PyTorch
- Roboflow (dataset source)

## Project Structure

```text
animal-detection-yolo11/
├── images/
│   ├── custom_model/
│   └── pretrained_model/
├── weights/
│   └── best.pt
├── main.py
├── segmentation.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/RugvedBane/animal-detection-yolo11.git
cd animal-detection-yolo11
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Object Detection

Run:

```bash
python main.py
```

Choose an option:

1. Detect in image
2. Detect in video
3. Exit

The script loads the fine-tuned model from `weights/best.pt`.

### Instance Segmentation

Run:

```bash
python segmentation.py
```

Choose an option:

1. Segment image
2. Segment video
3. Exit

The script uses pretrained YOLO11n-seg weights, which Ultralytics downloads automatically if they are not available locally.

## Limitations

- The fine-tuned detection model is limited to its 12 training classes.
- Predictions can vary depending on image quality, lighting, object visibility and camera movement.
- The segmentation implementation uses pretrained weights rather than a separately fine-tuned segmentation model.
- The pretrained detection examples are separate from the fine-tuned model's results.