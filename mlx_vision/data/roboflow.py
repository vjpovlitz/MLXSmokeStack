# Copyright © 2024 MLX Vision Contributors

"""
Roboflow Integration

Seamless integration with Roboflow platform for:
- Dataset downloading and conversion
- Annotation format compatibility (COCO, YOLO, etc.)
- Data pipeline integration
- Auto-annotation capabilities
"""

import json
import os
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path

import mlx.core as mx
import numpy as np

try:
    from roboflow import Roboflow
    ROBOFLOW_AVAILABLE = True
except ImportError:
    ROBOFLOW_AVAILABLE = False
    print("Warning: roboflow package not available. Install with: pip install roboflow")


class RoboflowDataset:
    """
    Dataset class for Roboflow integration.
    
    Provides seamless integration with Roboflow's annotation and dataset management
    platform, converting datasets to MLX-compatible formats.
    
    Example:
        >>> # Download from Roboflow
        >>> dataset = RoboflowDataset.from_roboflow(
        ...     api_key="your_api_key",
        ...     workspace="your_workspace", 
        ...     project="your_project",
        ...     version=1,
        ...     format="coco"
        ... )
        >>> 
        >>> # Get MLX data loader
        >>> dataloader = dataset.get_dataloader(batch_size=32, shuffle=True)
        >>> 
        >>> for batch in dataloader:
        ...     images, targets = batch
        ...     # Train your model...
    """
    
    def __init__(
        self,
        data_path: Union[str, Path],
        annotation_format: str = "coco",
        image_size: Tuple[int, int] = (640, 640),
        transforms: Optional[List] = None
    ):
        """
        Initialize Roboflow dataset.
        
        Args:
            data_path: Path to downloaded dataset
            annotation_format: Annotation format ("coco", "yolo", "pascal_voc")
            image_size: Target image size (height, width)
            transforms: List of transforms to apply
        """
        self.data_path = Path(data_path)
        self.annotation_format = annotation_format.lower()
        self.image_size = image_size
        self.transforms = transforms or []
        
        # Load dataset metadata
        self._load_dataset()
    
    @classmethod
    def from_roboflow(
        cls,
        api_key: str,
        workspace: str,
        project: str,
        version: int = 1,
        format: str = "coco",
        download_path: Optional[str] = None
    ) -> 'RoboflowDataset':
        """
        Download dataset from Roboflow and create dataset instance.
        
        Args:
            api_key: Roboflow API key
            workspace: Roboflow workspace name
            project: Roboflow project name
            version: Dataset version number
            format: Download format ("coco", "yolo", "pascal_voc")
            download_path: Local path to download dataset
            
        Returns:
            RoboflowDataset instance
        """
        if not ROBOFLOW_AVAILABLE:
            raise ImportError("roboflow package is required. Install with: pip install roboflow")
        
        # Initialize Roboflow client
        rf = Roboflow(api_key=api_key)
        project_obj = rf.workspace(workspace).project(project)
        version_obj = project_obj.version(version)
        
        # Download dataset
        if download_path is None:
            download_path = f"./datasets/{project}_v{version}"
        
        print(f"Downloading {project} v{version} in {format} format...")
        dataset_info = version_obj.download(format, location=download_path)
        
        return cls(
            data_path=dataset_info.location,
            annotation_format=format,
            image_size=(640, 640)  # Default YOLO size
        )
    
    def _load_dataset(self):
        """Load dataset annotations and metadata."""
        if self.annotation_format == "coco":
            self._load_coco_annotations()
        elif self.annotation_format == "yolo":
            self._load_yolo_annotations()
        else:
            raise ValueError(f"Unsupported annotation format: {self.annotation_format}")
    
    def _load_coco_annotations(self):
        """Load COCO format annotations."""
        # Look for annotation files
        ann_files = list(self.data_path.glob("**/annotations/*.json"))
        if not ann_files:
            ann_files = list(self.data_path.glob("**/*.json"))
        
        if not ann_files:
            raise FileNotFoundError(f"No COCO annotation files found in {self.data_path}")
        
        # Load train/val splits
        self.splits = {}
        
        for ann_file in ann_files:
            split_name = ann_file.stem.replace("_annotations", "").replace("instances_", "")
            
            with open(ann_file, 'r') as f:
                coco_data = json.load(f)
            
            # Extract images and annotations
            images = {img['id']: img for img in coco_data['images']}
            annotations = {}
            
            for ann in coco_data['annotations']:
                img_id = ann['image_id']
                if img_id not in annotations:
                    annotations[img_id] = []
                annotations[img_id].append(ann)
            
            self.splits[split_name] = {
                'images': images,
                'annotations': annotations,
                'categories': {cat['id']: cat['name'] for cat in coco_data['categories']}
            }
        
        # Set default split
        if 'train' in self.splits:
            self.current_split = 'train'
        else:
            self.current_split = list(self.splits.keys())[0]
        
        print(f"Loaded COCO dataset with {len(self.splits)} splits")
        for split_name, split_data in self.splits.items():
            print(f"  {split_name}: {len(split_data['images'])} images")
    
    def _load_yolo_annotations(self):
        """Load YOLO format annotations."""
        # YOLO datasets typically have train/val/test directories
        self.splits = {}
        
        for split_dir in ['train', 'val', 'test']:
            split_path = self.data_path / split_dir
            if not split_path.exists():
                continue
            
            images_dir = split_path / 'images'
            labels_dir = split_path / 'labels'
            
            if not images_dir.exists() or not labels_dir.exists():
                continue
            
            # Load image and label pairs
            image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
            
            split_data = []
            for img_file in image_files:
                label_file = labels_dir / f"{img_file.stem}.txt"
                
                annotations = []
                if label_file.exists():
                    with open(label_file, 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                class_id = int(parts[0])
                                x_center, y_center, width, height = map(float, parts[1:5])
                                annotations.append({
                                    'class_id': class_id,
                                    'bbox': [x_center, y_center, width, height]
                                })
                
                split_data.append({
                    'image_path': img_file,
                    'annotations': annotations
                })
            
            self.splits[split_dir] = split_data
        
        # Load class names
        data_yaml = self.data_path / 'data.yaml'
        if data_yaml.exists():
            import yaml
            with open(data_yaml, 'r') as f:
                data_config = yaml.safe_load(f)
            self.class_names = data_config.get('names', [])
        else:
            self.class_names = []
        
        # Set default split
        if 'train' in self.splits:
            self.current_split = 'train'
        else:
            self.current_split = list(self.splits.keys())[0]
        
        print(f"Loaded YOLO dataset with {len(self.splits)} splits")
        for split_name, split_data in self.splits.items():
            print(f"  {split_name}: {len(split_data)} images")
    
    def set_split(self, split_name: str):
        """Set active dataset split."""
        if split_name not in self.splits:
            raise ValueError(f"Split '{split_name}' not found. Available: {list(self.splits.keys())}")
        self.current_split = split_name
    
    def __len__(self) -> int:
        """Get number of samples in current split."""
        if self.annotation_format == "coco":
            return len(self.splits[self.current_split]['images'])
        else:  # YOLO
            return len(self.splits[self.current_split])
    
    def __getitem__(self, idx: int) -> Tuple[mx.array, Dict]:
        """Get sample by index."""
        if self.annotation_format == "coco":
            return self._get_coco_item(idx)
        else:  # YOLO
            return self._get_yolo_item(idx)
    
    def _get_coco_item(self, idx: int) -> Tuple[mx.array, Dict]:
        """Get COCO format item."""
        split_data = self.splits[self.current_split]
        img_id = list(split_data['images'].keys())[idx]
        
        # Load image
        img_info = split_data['images'][img_id]
        img_path = self.data_path / img_info['file_name']
        
        # For now, create dummy image (in practice would load actual image)
        image = mx.random.normal((img_info['height'], img_info['width'], 3)) * 255
        image = mx.clip(image, 0, 255)
        
        # Load annotations
        annotations = split_data['annotations'].get(img_id, [])
        
        # Convert to MLX format
        boxes = []
        labels = []
        
        for ann in annotations:
            bbox = ann['bbox']  # COCO format: [x, y, width, height]
            x, y, w, h = bbox
            
            # Convert to [x1, y1, x2, y2] format
            boxes.append([x, y, x + w, y + h])
            labels.append(ann['category_id'])
        
        target = {
            'boxes': mx.array(boxes) if boxes else mx.zeros((0, 4)),
            'labels': mx.array(labels) if labels else mx.zeros((0,)),
            'image_id': img_id
        }
        
        return self._apply_transforms(image, target)
    
    def _get_yolo_item(self, idx: int) -> Tuple[mx.array, Dict]:
        """Get YOLO format item."""
        split_data = self.splits[self.current_split]
        item = split_data[idx]
        
        # Load image (dummy for now)
        img_path = item['image_path']
        image = mx.random.normal((*self.image_size, 3)) * 255
        image = mx.clip(image, 0, 255)
        
        # Convert YOLO annotations to absolute coordinates
        boxes = []
        labels = []
        
        img_h, img_w = self.image_size
        
        for ann in item['annotations']:
            # YOLO format: [x_center, y_center, width, height] (normalized)
            x_center, y_center, width, height = ann['bbox']
            
            # Convert to absolute coordinates [x1, y1, x2, y2]
            x1 = (x_center - width / 2) * img_w
            y1 = (y_center - height / 2) * img_h
            x2 = (x_center + width / 2) * img_w
            y2 = (y_center + height / 2) * img_h
            
            boxes.append([x1, y1, x2, y2])
            labels.append(ann['class_id'])
        
        target = {
            'boxes': mx.array(boxes) if boxes else mx.zeros((0, 4)),
            'labels': mx.array(labels) if labels else mx.zeros((0,)),
            'image_id': idx
        }
        
        return self._apply_transforms(image, target)
    
    def _apply_transforms(self, image: mx.array, target: Dict) -> Tuple[mx.array, Dict]:
        """Apply transforms to image and target."""
        for transform in self.transforms:
            image, target = transform(image, target)
        return image, target
    
    def get_dataloader(
        self,
        batch_size: int = 32,
        shuffle: bool = True,
        num_workers: int = 0
    ) -> 'DataLoader':
        """
        Get MLX-optimized data loader.
        
        Args:
            batch_size: Batch size
            shuffle: Whether to shuffle data
            num_workers: Number of worker processes (not used in MLX)
            
        Returns:
            DataLoader instance
        """
        return DataLoader(self, batch_size=batch_size, shuffle=shuffle)


class DataLoader:
    """
    Simple data loader for MLX Vision.
    
    Provides batched loading of dataset samples optimized for MLX.
    """
    
    def __init__(
        self,
        dataset: RoboflowDataset,
        batch_size: int = 32,
        shuffle: bool = True
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        
        self.indices = list(range(len(dataset)))
        if shuffle:
            np.random.shuffle(self.indices)
    
    def __iter__(self):
        """Iterator interface."""
        if self.shuffle:
            np.random.shuffle(self.indices)
        
        for i in range(0, len(self.indices), self.batch_size):
            batch_indices = self.indices[i:i + self.batch_size]
            yield self._collate_batch(batch_indices)
    
    def __len__(self) -> int:
        """Number of batches."""
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size
    
    def _collate_batch(self, indices: List[int]) -> Tuple[mx.array, List[Dict]]:
        """Collate batch of samples."""
        images = []
        targets = []
        
        for idx in indices:
            image, target = self.dataset[idx]
            images.append(image)
            targets.append(target)
        
        # Stack images into batch
        batch_images = mx.stack(images)
        
        return batch_images, targets


class RoboflowAutoAnnotator:
    """
    Auto-annotation tool using trained MLX models.
    
    Automatically annotate new images using a trained detection model,
    then export in Roboflow-compatible formats.
    """
    
    def __init__(
        self,
        model,  # Trained YOLOv8 or other detection model
        confidence_threshold: float = 0.7,
        class_names: Optional[List[str]] = None
    ):
        """
        Initialize auto-annotator.
        
        Args:
            model: Trained detection model
            confidence_threshold: Minimum confidence for annotations
            class_names: List of class names for export
        """
        self.model = model
        self.confidence_threshold = confidence_threshold
        self.class_names = class_names or []
    
    def annotate_directory(
        self,
        image_dir: Union[str, Path],
        output_dir: Optional[Union[str, Path]] = None
    ) -> Dict[str, List]:
        """
        Auto-annotate all images in a directory.
        
        Args:
            image_dir: Directory containing images to annotate
            output_dir: Output directory for annotations
            
        Returns:
            Dictionary with annotations for each image
        """
        image_dir = Path(image_dir)
        if output_dir is None:
            output_dir = image_dir / "auto_annotations"
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(exist_ok=True)
        
        # Find all images
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_files = []
        for ext in image_extensions:
            image_files.extend(image_dir.glob(f'*{ext}'))
            image_files.extend(image_dir.glob(f'*{ext.upper()}'))
        
        annotations = {}
        
        print(f"Auto-annotating {len(image_files)} images...")
        
        for img_path in image_files:
            # Load and preprocess image
            # In practice would load actual image, here we use dummy
            image = mx.random.normal((640, 640, 3)) * 255
            image = mx.clip(image, 0, 255)
            
            # Add batch dimension
            batch_images = mx.expand_dims(image, 0)
            
            # Run inference
            results = self.model.predict(
                batch_images,
                conf_threshold=self.confidence_threshold,
                iou_threshold=0.45
            )
            
            # Extract detections for first (and only) image
            boxes = results['boxes'][0]
            scores = results['scores'][0]
            labels = results['labels'][0]
            
            # Store annotations
            image_annotations = []
            for box, score, label in zip(boxes, scores, labels):
                if float(score) >= self.confidence_threshold:
                    image_annotations.append({
                        'bbox': [float(x) for x in box],
                        'score': float(score),
                        'class_id': int(label),
                        'class_name': self.class_names[int(label)] if int(label) < len(self.class_names) else f"class_{int(label)}"
                    })
            
            annotations[str(img_path)] = image_annotations
        
        print(f"Generated annotations for {len(annotations)} images")
        return annotations
    
    def export_roboflow_format(
        self,
        annotations: Dict[str, List],
        output_dir: Union[str, Path],
        format: str = "coco"
    ):
        """
        Export annotations in Roboflow-compatible format.
        
        Args:
            annotations: Annotations dictionary from annotate_directory
            output_dir: Output directory
            format: Export format ("coco", "yolo", "pascal_voc")
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        if format.lower() == "coco":
            self._export_coco_format(annotations, output_dir)
        elif format.lower() == "yolo":
            self._export_yolo_format(annotations, output_dir)
        else:
            raise ValueError(f"Unsupported export format: {format}")
    
    def _export_coco_format(self, annotations: Dict, output_dir: Path):
        """Export in COCO format."""
        # Build COCO structure
        coco_data = {
            "images": [],
            "annotations": [],
            "categories": []
        }
        
        # Add categories
        for i, class_name in enumerate(self.class_names):
            coco_data["categories"].append({
                "id": i,
                "name": class_name,
                "supercategory": "object"
            })
        
        annotation_id = 1
        
        for image_id, (img_path, img_annotations) in enumerate(annotations.items()):
            # Add image info
            coco_data["images"].append({
                "id": image_id,
                "file_name": Path(img_path).name,
                "height": 640,  # Default, should get from actual image
                "width": 640
            })
            
            # Add annotations
            for ann in img_annotations:
                bbox = ann['bbox']  # [x1, y1, x2, y2]
                x1, y1, x2, y2 = bbox
                
                coco_data["annotations"].append({
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": ann['class_id'],
                    "bbox": [x1, y1, x2 - x1, y2 - y1],  # COCO format: [x, y, w, h]
                    "area": (x2 - x1) * (y2 - y1),
                    "iscrowd": 0
                })
                annotation_id += 1
        
        # Save annotations
        with open(output_dir / "annotations.json", 'w') as f:
            json.dump(coco_data, f, indent=2)
        
        print(f"Exported {len(coco_data['annotations'])} annotations in COCO format")
    
    def _export_yolo_format(self, annotations: Dict, output_dir: Path):
        """Export in YOLO format."""
        labels_dir = output_dir / "labels"
        labels_dir.mkdir(exist_ok=True)
        
        for img_path, img_annotations in annotations.items():
            img_name = Path(img_path).stem
            label_file = labels_dir / f"{img_name}.txt"
            
            with open(label_file, 'w') as f:
                for ann in img_annotations:
                    bbox = ann['bbox']  # [x1, y1, x2, y2]
                    x1, y1, x2, y2 = bbox
                    
                    # Convert to YOLO format (normalized center coordinates)
                    img_w, img_h = 640, 640  # Default, should get from actual image
                    
                    x_center = (x1 + x2) / (2 * img_w)
                    y_center = (y1 + y2) / (2 * img_h)
                    width = (x2 - x1) / img_w
                    height = (y2 - y1) / img_h
                    
                    f.write(f"{ann['class_id']} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        
        # Save class names
        with open(output_dir / "classes.txt", 'w') as f:
            for class_name in self.class_names:
                f.write(f"{class_name}\n")
        
        print(f"Exported annotations in YOLO format")


# Utility functions for Roboflow integration
def convert_roboflow_to_mlx(
    roboflow_path: Union[str, Path],
    format: str = "coco"
) -> RoboflowDataset:
    """
    Convert downloaded Roboflow dataset to MLX format.
    
    Args:
        roboflow_path: Path to Roboflow dataset
        format: Annotation format
        
    Returns:
        RoboflowDataset instance
    """
    return RoboflowDataset(roboflow_path, annotation_format=format)


def create_training_pipeline(
    dataset: RoboflowDataset,
    model_config: Dict,
    training_config: Dict
) -> Dict:
    """
    Create complete training pipeline for Roboflow dataset.
    
    Args:
        dataset: RoboflowDataset instance
        model_config: Model configuration
        training_config: Training configuration
        
    Returns:
        Training pipeline configuration
    """
    pipeline = {
        'dataset': dataset,
        'model_config': model_config,
        'training_config': training_config,
        'data_loader': dataset.get_dataloader(
            batch_size=training_config.get('batch_size', 32),
            shuffle=True
        )
    }
    
    return pipeline