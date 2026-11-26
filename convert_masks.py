import numpy as np
import cv2
from pathlib import Path
 

DATA_DIR = Path("data")
 

def load_mask(mask_path):

    mask = cv2.imread(str(mask_path),
                      cv2.IMREAD_GRAYSCALE)   
     
    return mask         

def classes_identifier(mask):

    classes = np.unique(mask)
    return classes


def binary_converter(mask,class_id):

    binary_mask = (mask == class_id).astype(np.uint8)*255  
    return binary_mask

def extract_contours(binary_mask):

    contours, _ = cv2.findContours(binary_mask,
                                   cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    
    return contours

def normalize_polygon(contour, width, height):

    polygon = []
    for point in contour:

        x, y = point[0]
        x = x / width
        y = y / height
        polygon.append(x)
        polygon.append(y)
    return polygon

def write_annotation(file, class_id, polygon):
    
    polygon = [str(coord) for coord in polygon] 
    polygon_str = " ".join(polygon)
    file.write(f"{class_id} {polygon_str}\n")


def convert_dataset(split):

    # image_dir = DATA_DIR / "images" / split
    mask_dir = DATA_DIR / "masks" / split
    label_dir = DATA_DIR / "labels" / split

    for mask_path in mask_dir.glob("*.png"):

        mask = load_mask(mask_path)
        height,width = mask.shape

        classes = classes_identifier(mask)
        label_path = label_dir / f"{mask_path.stem}.txt"

        with open(label_path, "w") as file:

            for class_id in classes:

                binary_mask = binary_converter(mask,class_id)
                contours = extract_contours(binary_mask)

                for contour in contours:

                    polygon = normalize_polygon(contour,width,height)
                    write_annotation(file,class_id,polygon)


if __name__ == "__main__":
    
    convert_dataset("train")
    convert_dataset("val")