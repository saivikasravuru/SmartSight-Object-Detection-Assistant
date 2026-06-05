# SmartSight Object Detection Assistant

A beginner-friendly object detection project built with Python, OpenCV, and Ultralytics YOLOv8.

The application:

- Opens your webcam automatically
- Detects objects in real time
- Draws bounding boxes with labels and confidence scores
- Counts detected objects in each frame
- Displays a live FPS counter
- Closes when you press `Q`

## Project Structure

```text
SmartSightObjectDetection/
|-- main.py
|-- capture_dataset.py
|-- detector.py
|-- train_custom_model.py
|-- data/
|   `-- custom_dataset.yaml
|-- dataset/
|   |-- images/
|   `-- labels/
|-- requirements.txt
|-- models/
|   `-- yolov8n.pt
`-- README.md
```

## Features

- Real-time webcam capture using OpenCV
- YOLOv8 object detection for all standard COCO classes
- Bounding boxes with class names and confidence percentages
- Per-frame object counting
- FPS monitoring for performance tracking
- Smooth webcam mode using background frame capture
- Adjustable confidence threshold and inference size
- Support for swapping to a larger YOLOv8 model when you need better accuracy
- Optional frame skipping to reduce lag on slower laptops
- Custom object training workflow for classes like `earpods` and `pen`
- Optional two-model detection: one general model plus one small-object model
- Smoother box movement to reduce shaky bounding boxes

## Requirements

- Python 3.9 or newer recommended
- A working webcam
- Internet on first run if you do not manually place `yolov8n.pt` inside the `models/` folder

## Installation

You can install the dependencies with either the separate commands below:

```bash
pip install ultralytics
pip install opencv-python
pip install numpy
```

Or install everything from the requirements file:

```bash
pip install -r requirements.txt
```

## Model File

This project looks for local models in this order:

- `models/yolov8n.pt`
- `models/yolov8s.pt`
- `models/yolov8m.pt`
- `models/yolov8l.pt`
- `models/yolov8x.pt`

If none of them are present, Ultralytics will try to use `yolov8n.pt` directly and usually auto-download it on the first run.

If `models/custom_best.pt` exists, the app will use that first. This is the recommended path for your own objects such as `earpods`, `pen`, `keys`, or `wallet`.

If `models/custom_small_objects.pt` or `models/custom_best.pt` exists, it can also be used as a second small-object detector alongside the main YOLO model.

If you prefer the manual setup:

1. Create a folder named `models`
2. Download `yolov8s.pt` for better accuracy, or `yolov8n.pt` for better speed
3. Place it inside the `models/` folder

## How to Run

```bash
python main.py
```

You can also choose a different camera, confidence threshold, or frame size:

```bash
python main.py --camera 0 --confidence 0.4 --width 640 --height 480
```

For a smoother webcam feed, start with:

```bash
python main.py --confidence 0.25 --imgsz 640 --frame-skip 1
```

If the window still feels heavy on your laptop, try:

```bash
python main.py --confidence 0.25 --imgsz 640 --frame-skip 2
```

If the green boxes feel too shaky, try slightly higher smoothing:

```bash
python main.py --smoothness 0.75
```

If you want stronger detection accuracy than `yolov8n`, use a larger model such as `yolov8s.pt`:

```bash
python main.py --model models/yolov8s.pt --confidence 0.25 --imgsz 960
```

For the best balance between smoothness and accuracy on most laptops:

```bash
python main.py --model models/yolov8n.pt --confidence 0.25 --imgsz 640 --frame-skip 1
```

To use your trained custom model explicitly:

```bash
python main.py --model models/custom_best.pt
```

To run two models together, use one general model and one custom small-object model:

```bash
python main.py --model models/yolov8n.pt --small-model models/custom_best.pt --small-confidence 0.2 --small-imgsz 960
```

## How It Works

1. The webcam starts when the application launches.
2. Each video frame is passed to the YOLOv8 model.
3. The model predicts object classes and bounding boxes.
4. The program draws labels and confidence scores.
5. It counts objects in the current frame.
6. FPS is calculated and shown live on the screen.
7. Press `Q` to quit the window.

## Example Output

- `Person 98%`
- `Bottle 95%`
- `Laptop 99%`
- `FPS: 28.5`
- `Person: 4`
- `Car: 2`

## Supported Detection Classes

The application supports all standard YOLOv8 COCO classes, including:

- Person
- Car
- Bus
- Truck
- Motorcycle
- Bicycle
- Dog
- Cat
- Bottle
- Chair
- Laptop
- Cell phone
- Backpack
- Suitcase

## Custom Object Detection

If you need objects like `earpods`, `pen`, or other items that standard YOLO does not know well, train a custom model.

### Step 1: Capture Images

Capture many images for each object from different angles, distances, and backgrounds.

Example:

```bash
python capture_dataset.py --class-name earpods --split train
python capture_dataset.py --class-name pen --split train
python capture_dataset.py --class-name mobile --split train
python capture_dataset.py --class-name bottle --split train
```

Also capture validation images:

```bash
python capture_dataset.py --class-name earpods --split val
python capture_dataset.py --class-name pen --split val
```

### Step 2: Annotate the Images

Label each image with bounding boxes using a tool such as:

- LabelImg
- CVAT
- Roboflow

Save labels in YOLO format inside:

- `dataset/labels/train`
- `dataset/labels/val`

### Step 3: Update the Class List

The project now includes a practical custom class list in [data/custom_dataset.yaml](/d:/Real-Time%20Object%20Detection%20System%20Using%20Python%20and%20YOLOv8/data/custom_dataset.yaml):

- `book`
- `notebook`
- `pen`
- `pencil`
- `eraser`
- `calculator`
- `water_bottle`
- `headphones`
- `charger`
- `power_bank`
- `wallet`
- `watch`
- `glasses`

You can keep this list as-is for a strong college project, or edit it if you want to swap any classes.

### Step 4: Train the Model

```bash
python train_custom_model.py --data data/custom_dataset.yaml --model models/yolov8n.pt --epochs 50 --imgsz 640 --batch 8
```

After training, the script copies the best weights to:

- `models/custom_best.pt`

### Step 5: Run the Webcam App with the Trained Model

```bash
python main.py --model models/custom_best.pt
```

Or combine it with the standard YOLO model:

```bash
python main.py --model models/yolov8n.pt --small-model models/custom_best.pt
```

Or simply run:

```bash
python main.py
```

If `models/custom_best.pt` exists, the app will use it automatically.

## Performance Tips

- Use `yolov8n.pt` for the smoothest live webcam experience
- Use `yolov8s.pt` only when you want higher accuracy and your laptop can handle it
- Use a second custom model for tiny objects instead of forcing the general model to guess them
- Start with `640x480` for a good speed and quality balance
- Lower `--confidence` to `0.25` if objects are being missed
- Increase `--imgsz` to `960` only if your webcam feed is still smooth
- Use `--small-imgsz 960` or `1280` for better tiny-object detection
- Increase `--frame-skip` to `2` or `3` if the window freezes or stutters
- Increase `--smoothness` to `0.75` if the boxes flicker or jump too much
- Close other heavy applications while using the webcam
- Ensure good lighting for better detection results
- Lower your webcam resolution if FPS is too low
- For custom objects, collect at least 100 to 300 labeled images per class for a useful first model
- Include hand-held, partially covered, bright, dark, near, and far examples in the dataset

## Notes

- The exact FPS depends on your CPU, GPU, webcam resolution, and lighting conditions
- On a normal laptop, `yolov8n` is the best starting point for smoother real-time performance
- `yolov8n` is usually the best choice for low-lag webcam detection
- `yolov8s` is more accurate, but it can cause stutter on some laptops
- Small objects like pens and earbuds usually require a custom-trained model to work well
- If your webcam does not open, check system camera permissions
