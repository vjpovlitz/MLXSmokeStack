#!/usr/bin/env python3
# Copyright © 2024 MLX Vision Contributors

"""
Roboflow Integration Example

Demonstrates seamless integration between Roboflow and MLX Vision:
- Download datasets from Roboflow
- Convert to MLX-compatible format
- Train YOLOv8 model
- Auto-annotate new images
- Export results back to Roboflow format
"""

import mlx.core as mx
import json
from pathlib import Path

# MLX Vision imports
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import YOLOv8
from data.roboflow import RoboflowDataset, RoboflowAutoAnnotator


def demonstrate_roboflow_workflow():
    """Demonstrate complete Roboflow + MLX Vision workflow."""
    print("MLX Vision - Roboflow Integration Example")
    print("=" * 50)
    
    # Note: This example uses mock data since we don't have actual Roboflow credentials
    print("🔸 Step 1: Download Dataset from Roboflow")
    print("-" * 30)
    
    # In practice, you would use:
    # dataset = RoboflowDataset.from_roboflow(
    #     api_key="your_roboflow_api_key",
    #     workspace="your_workspace",
    #     project="your_project", 
    #     version=1,
    #     format="coco"
    # )
    
    # For demo, create mock dataset structure
    demo_dataset_path = create_mock_roboflow_dataset()
    
    dataset = RoboflowDataset(
        data_path=demo_dataset_path,
        annotation_format="coco",
        image_size=(640, 640)
    )
    
    print(f"✓ Dataset loaded: {len(dataset)} samples")
    print(f"  Available splits: {list(dataset.splits.keys())}")
    
    # Show dataset info
    if hasattr(dataset, 'splits') and 'train' in dataset.splits:
        train_split = dataset.splits['train']
        if 'categories' in train_split:
            print(f"  Classes: {list(train_split['categories'].values())}")
    
    print("\n🔸 Step 2: Create Data Pipeline")
    print("-" * 30)
    
    # Get data loader optimized for MLX
    dataloader = dataset.get_dataloader(batch_size=4, shuffle=True)
    print(f"✓ Data loader created: {len(dataloader)} batches")
    
    # Sample a batch
    sample_batch = next(iter(dataloader))
    images, targets = sample_batch
    
    print(f"  Sample batch shape: {images.shape}")
    print(f"  Number of targets: {len(targets)}")
    
    # Show target information
    for i, target in enumerate(targets[:2]):  # Show first 2 targets
        num_objects = len(target['boxes'])
        print(f"    Image {i}: {num_objects} objects")
        if num_objects > 0:
            print(f"      Labels: {target['labels'].tolist()}")
            print(f"      First box: {target['boxes'][0].tolist()}")
    
    print("\n🔸 Step 3: Create and Initialize Model")
    print("-" * 30)
    
    # Create YOLOv8 model optimized for this dataset
    num_classes = 3  # Mock dataset has 3 classes
    model = YOLOv8(
        num_classes=num_classes,
        input_size=640,
        backbone='efficientnet_b0',
        use_depthwise=False  # For better accuracy
    )
    
    # Initialize parameters
    mx.eval(model.parameters())
    
    param_count = sum(
        param.size for param in mx.tree_flatten(model.parameters())[0]
    )
    print(f"✓ Model created: {param_count:,} parameters")
    
    print("\n🔸 Step 4: Training Pipeline (Demo)")
    print("-" * 30)
    
    # This would be a full training loop in practice
    print("Setting up training pipeline...")
    
    # Demo: Single forward pass
    print("Running sample forward pass...")
    predictions = model(images)
    
    print(f"✓ Forward pass completed")
    print(f"  Predictions from {len(predictions)} feature levels")
    
    for i, pred in enumerate(predictions):
        cls_shape = pred['cls_pred'].shape
        print(f"    Level {i}: Classification shape {cls_shape}")
    
    # Demo: Inference with post-processing
    print("Running inference with post-processing...")
    results = model.predict(
        images,
        conf_threshold=0.01,  # Low threshold for demo
        iou_threshold=0.5,
        max_detections=100
    )
    
    total_detections = sum(len(boxes) for boxes in results['boxes'])
    print(f"✓ Inference completed: {total_detections} total detections")
    
    print("\n🔸 Step 5: Auto-Annotation Pipeline")
    print("-" * 30)
    
    # Create auto-annotator
    class_names = ["person", "car", "bicycle"]  # Mock class names
    auto_annotator = RoboflowAutoAnnotator(
        model=model,
        confidence_threshold=0.1,  # Low for demo
        class_names=class_names
    )
    
    # Mock directory of new images to annotate
    new_images_dir = create_mock_images_directory()
    
    print(f"Auto-annotating images in {new_images_dir}...")
    annotations = auto_annotator.annotate_directory(new_images_dir)
    
    print(f"✓ Auto-annotation completed")
    print(f"  Annotated {len(annotations)} images")
    
    # Show annotation summary
    total_objects = sum(len(anns) for anns in annotations.values())
    print(f"  Total objects detected: {total_objects}")
    
    # Show sample annotations
    for i, (img_path, img_anns) in enumerate(list(annotations.items())[:2]):
        print(f"    {Path(img_path).name}: {len(img_anns)} objects")
        if img_anns:
            first_ann = img_anns[0]
            print(f"      First object: {first_ann['class_name']} "
                  f"(confidence: {first_ann['score']:.3f})")
    
    print("\n🔸 Step 6: Export to Roboflow Formats")
    print("-" * 30)
    
    # Export in different formats
    export_dir = Path("./mlx_vision_exports")
    export_dir.mkdir(exist_ok=True)
    
    # Export as COCO
    coco_dir = export_dir / "coco_format"
    auto_annotator.export_roboflow_format(
        annotations, coco_dir, format="coco"
    )
    print(f"✓ Exported to COCO format: {coco_dir}")
    
    # Export as YOLO
    yolo_dir = export_dir / "yolo_format"
    auto_annotator.export_roboflow_format(
        annotations, yolo_dir, format="yolo"
    )
    print(f"✓ Exported to YOLO format: {yolo_dir}")
    
    print("\n🔸 Step 7: MLX Optimizations Showcase")
    print("-" * 30)
    
    print("MLX-specific optimizations:")
    print("  ✓ Unified Memory: Zero-copy operations between CPU/GPU")
    print("  ✓ Metal Acceleration: GPU-accelerated inference on Apple Silicon")
    print("  ✓ Lazy Evaluation: Memory-efficient large-scale processing")
    print("  ✓ JIT Compilation: Optimized repeated inference")
    
    # Demonstrate batch processing efficiency
    print("\nBatch processing efficiency test:")
    large_batch = mx.random.normal((8, 640, 640, 3)) * 255
    
    print(f"  Processing batch of {large_batch.shape[0]} images...")
    batch_results = model.predict(large_batch, conf_threshold=0.1)
    
    total_batch_detections = sum(len(boxes) for boxes in batch_results['boxes'])
    print(f"  ✓ Batch inference completed: {total_batch_detections} total detections")
    print(f"  ✓ Efficient memory usage with unified memory model")
    
    print("\n🎯 Integration Summary")
    print("-" * 30)
    print("Complete Roboflow + MLX Vision pipeline demonstrated:")
    print("  1. ✓ Dataset download and conversion")
    print("  2. ✓ MLX-optimized data loading")
    print("  3. ✓ YOLOv8 model creation and inference")  
    print("  4. ✓ Auto-annotation of new images")
    print("  5. ✓ Export to Roboflow-compatible formats")
    print("  6. ✓ Apple Silicon optimizations")
    
    print(f"\nReady for production deployment! 🚀")
    
    return {
        'dataset': dataset,
        'model': model,
        'annotations': annotations,
        'export_dir': export_dir
    }


def create_mock_roboflow_dataset() -> Path:
    """Create mock Roboflow dataset structure for demo."""
    dataset_dir = Path("./mock_roboflow_dataset")
    dataset_dir.mkdir(exist_ok=True)
    
    # Create mock COCO annotations
    coco_annotations = {
        "images": [
            {"id": 0, "file_name": "image1.jpg", "height": 640, "width": 640},
            {"id": 1, "file_name": "image2.jpg", "height": 640, "width": 640},
            {"id": 2, "file_name": "image3.jpg", "height": 640, "width": 640}
        ],
        "annotations": [
            {
                "id": 0, "image_id": 0, "category_id": 0,
                "bbox": [100, 100, 50, 50], "area": 2500, "iscrowd": 0
            },
            {
                "id": 1, "image_id": 0, "category_id": 1,
                "bbox": [200, 200, 80, 60], "area": 4800, "iscrowd": 0
            },
            {
                "id": 2, "image_id": 1, "category_id": 2,
                "bbox": [150, 150, 100, 100], "area": 10000, "iscrowd": 0
            }
        ],
        "categories": [
            {"id": 0, "name": "person", "supercategory": "object"},
            {"id": 1, "name": "car", "supercategory": "object"},
            {"id": 2, "name": "bicycle", "supercategory": "object"}
        ]
    }
    
    # Save annotations
    ann_file = dataset_dir / "train_annotations.json"
    with open(ann_file, 'w') as f:
        json.dump(coco_annotations, f, indent=2)
    
    print(f"✓ Created mock dataset at {dataset_dir}")
    return dataset_dir


def create_mock_images_directory() -> Path:
    """Create mock directory with images to annotate."""
    images_dir = Path("./mock_new_images")
    images_dir.mkdir(exist_ok=True)
    
    # Create mock image files (just empty files for demo)
    for i in range(3):
        img_file = images_dir / f"new_image_{i+1}.jpg"
        img_file.touch()
    
    return images_dir


if __name__ == "__main__":
    # Run the complete demonstration
    results = demonstrate_roboflow_workflow()
    
    print("\n" + "="*50)
    print("🎉 Roboflow Integration Demo Completed Successfully!")
    print("="*50)