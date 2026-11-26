# PlateCalc Project

**Aryan Gagare** — 2025B3PS1394G

---

## 1 Problem Statement

Even with a clear framework, we had to carefully rethink our approach for each step. The core problem is that you can't simply see calories in a photo. To get an accurate count, a system has to identify the food, estimate the portion size, and match it with nutrition data — all while handling tricky lighting, camera angles, and overlapping items. We quickly realized that training a single model to just "guess" calories directly from an image would require a massive dataset and still be highly inaccurate. Instead, we built a step-by-step pipeline:

1. **Detect and Segment:** We use YOLOv8-Seg to identify and outline individual food items.
2. **Estimate Quantity:** We calculate portion sizes based on those outlines using visual heuristics.
3. **Calculate Calories:** We pull accurate nutritional data from the USDA API to compute the final total.

Breaking the system down this way makes it much easier to debug, explain, and upgrade one piece at a time without breaking the entire workflow.

---

## 2 Dataset Preparation

### 2.1 Dataset Overview

PlateCalc uses the **FoodSeg103** dataset to train the food segmentation model. FoodSeg103 is a publicly available food image dataset containing 103 food categories with pixel-level segmentation annotations. Unlike object detection datasets that provide only bounding boxes, FoodSeg103 labels every pixel belonging to a food item, making it suitable for semantic and instance segmentation tasks.

Pixel-level annotations are essential because calorie estimation depends not only on identifying the food category but also on accurately estimating the visible area occupied by each food item. Bounding boxes often include unnecessary background pixels, whereas segmentation masks precisely represent the actual shape of the food.

### 2.2 Dataset Structure

#### 2.2.1 Directory Structure

The FoodSeg103 dataset is organized into separate directories for images, segmentation masks, and YOLO annotation files.

```
data/
├── images/
│   ├── train/
│   └── val/
├── masks/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

#### 2.2.2 Images and Masks

Each RGB image serves as the input to the segmentation model, while its corresponding segmentation mask acts as the ground-truth annotation. Storing images and masks separately maintains a one-to-one mapping between every image and its annotation while simplifying the data loading pipeline during training.

#### 2.2.3 Training and Validation Split

Machine learning models learn patterns from the training dataset. After each training epoch, the model is evaluated using a separate validation dataset containing previously unseen images. This evaluation measures the model's ability to generalize and helps detect problems such as overfitting.

Although YOLO expects this directory structure, separating training and validation data is a standard machine learning practice rather than a framework-specific requirement.

### 2.3 Understanding Digital Images

Before understanding segmentation masks, it is important to understand how computers represent digital images.

Unlike humans, computers do not recognize objects such as rice, apples, or pizza directly. Instead, every image is represented as a multidimensional numerical array in which every element stores numerical information about a pixel.

#### 2.3.1 RGB Images

A colour image is represented as a three-dimensional array with the following shape:

```
(Height, Width, Channels)
```

For example,

```
(720, 1280, 3)
```

indicates:

- Height = 720 pixels
- Width = 1280 pixels
- Channels = 3

The three channels correspond to the Red, Green and Blue colour components. Every pixel stores three intensity values ranging from 0 to 255.

| RGB Value     | Colour     |
|---------------|------------|
| (255, 0, 0)   | Pure Red   |
| (0, 255, 0)   | Pure Green |
| (0, 0, 255)   | Pure Blue  |
| (255, 255, 255) | White    |
| (0, 0, 0)     | Black      |

*Table 1: Examples of RGB pixel values.*

#### 2.3.2 Segmentation Masks

Unlike RGB images, segmentation masks do not contain colour information. Instead, each pixel stores a semantic class identifier that specifies the food category to which the pixel belongs.

For example,

| Class ID | Food Category |
|----------|---------------|
| 0        | Background    |
| 1        | Rice          |
| 2        | Chicken       |
| 3        | Apple         |

*Table 2: Example semantic class identifiers.*

A segmentation mask therefore has the shape

```
(Height, Width)
```

instead of

```
(Height, Width, 3)
```

Since every pixel stores only one class identifier, a single grayscale channel is sufficient. This significantly reduces memory usage while preserving all annotation information.

One segmentation mask can simultaneously represent multiple food categories because different image regions contain different class identifiers.

### 2.4 Converting FoodSeg103 Masks to YOLO Format

Although FoodSeg103 provides accurate pixel-level segmentation masks, these masks cannot be used directly for training a YOLOv8 segmentation model.

FoodSeg103 stores annotations as **grayscale raster masks**, whereas YOLOv8 expects each object to be represented as a polygon consisting of normalized boundary coordinates stored in a text file.

Therefore, an intermediate preprocessing pipeline was developed to convert every segmentation mask into the YOLO segmentation annotation format.

### 2.5 Annotation Conversion Pipeline

Figure 1 illustrates the preprocessing pipeline used to convert FoodSeg103 segmentation masks into YOLO-compatible polygon annotations.

![Figure 1: Pipeline for converting FoodSeg103 segmentation masks into YOLO segmentation annotations.](images/fig1_annotation_pipeline.png)

*Figure 1: Pipeline for converting FoodSeg103 segmentation masks into YOLO segmentation annotations.*

### 2.6 Solution Approach

The annotation conversion pipeline consists of the following stages.

1. Load the grayscale segmentation mask.
2. Identify every semantic class present in the mask.
3. Generate an individual binary mask for each detected class.
4. Extract object contours using OpenCV.
5. Convert contours into polygon vertices.
6. Normalize every coordinate using the image dimensions.
7. Store the normalized polygon coordinates in YOLO segmentation label files.

This preprocessing stage bridges the gap between the annotation format provided by FoodSeg103 and the polygon-based annotation format required by YOLOv8.

### 2.7 Design Decisions

| Decision | Reason |
|----------|--------|
| Pixel-level segmentation dataset | Provides accurate food area estimation instead of approximate bounding boxes. |
| Separate image and mask directories | Maintains a one-to-one mapping between images and annotations. |
| Training and validation split | Evaluates model performance on previously unseen data. |
| Single-channel grayscale masks | Only one class identifier is required per pixel. |
| Polygon-based annotations | Required by YOLOv8 segmentation for efficient training. |
| Normalized coordinates | Makes annotations independent of image resolution. |

*Table 3: Design Decisions During Dataset Preparation.*

---

## 3 Model Selection and Training

### 3.1 Why Instance Segmentation?

Traditional object detection represents each object using a rectangular bounding box. Although this approach is sufficient for localization, it is not suitable for food portion estimation because bounding boxes include a significant amount of background pixels and fail to capture the actual shape of irregularly shaped food items.

Since PlateCalc estimates calories based on the quantity of food present, it is necessary to accurately determine the visible area occupied by each food item. This requires pixel-level localization rather than approximate rectangular regions.

Instance segmentation addresses this limitation by generating an independent, pixel-accurate segmentation mask for every detected food item. Consequently, multiple instances of the same food category are represented separately while preserving their precise boundaries. These masks form the foundation for subsequent area, volume, weight, and calorie estimation.

### 3.2 Why YOLOv8-Seg?

YOLO (You Only Look Once) is a state-of-the-art real-time object detection framework designed to perform object localization and classification in a single forward pass through the network. Compared to traditional two-stage detectors, YOLO offers significantly faster inference while maintaining high detection accuracy.

For PlateCalc, the YOLOv8-Seg variant was selected because it extends the standard YOLO architecture by incorporating an instance segmentation branch. In addition to predicting object classes and bounding boxes, the model also generates pixel-level segmentation masks for every detected object.

This combination of high inference speed and accurate segmentation makes YOLOv8-Seg well suited for real-time food recognition and calorie estimation applications.

### 3.3 YOLOv8-Seg Architecture

The YOLOv8-Seg architecture consists of three primary components, each responsible for a specific stage of the prediction process.

#### 3.3.1 Backbone

The backbone serves as the feature extraction network. It processes the input image through multiple convolutional layers to learn hierarchical visual features such as edges, textures, shapes, and object-level representations. These extracted features provide the foundation for subsequent detection and segmentation tasks.

#### 3.3.2 Neck

The neck combines feature maps obtained at different resolutions using Feature Pyramid Networks (FPN) and Path Aggregation Networks (PAN). By fusing information from multiple scales, the model can effectively detect both small and large food items within the same image.

#### 3.3.3 Detection and Segmentation Heads

The final stage consists of two prediction branches.

- **Detection Head:** Predicts the object class, confidence score, and bounding box coordinates for each detected food item.
- **Segmentation Head:** Generates a pixel-level segmentation mask corresponding to each detected object, accurately outlining its visible boundaries.

Together, these two branches enable simultaneous object detection and instance segmentation in a single forward pass.

### 3.4 Training Strategy

Training a deep learning model from scratch requires large datasets and substantial computational resources. To overcome these challenges, several engineering decisions were made during model development.

#### 3.4.1 Transfer Learning

Instead of initializing the model with random weights, pretrained YOLOv8-Seg weights were used as the starting point. These pretrained weights already capture generic visual features learned from large-scale datasets.

The model was then fine-tuned using the FoodSeg103 dataset, allowing it to adapt its learned representations specifically for food recognition and segmentation. This significantly reduced the required training time while improving convergence and overall model performance.

#### 3.4.2 GPU-Accelerated Training

Model training was performed using Google Colab, which provides access to cloud-based NVIDIA GPUs. GPU acceleration substantially reduced the computational time required for training and enabled experimentation with different hyperparameter configurations that would have been impractical on local hardware.

#### 3.4.3 Training Pipeline

After converting the FoodSeg103 annotations into YOLO segmentation format, the dataset configuration was specified using the `data.yaml` file.

The model was then trained over multiple epochs while monitoring both training and validation losses. This process helped determine the optimal stopping point before overfitting occurred. The model weights corresponding to the best validation performance were automatically saved as `best.pt`, which was subsequently used for inference in PlateCalc.

### 3.5 Key Learnings

Developing the training pipeline provided practical experience with the complete deep learning workflow, beginning with dataset preparation and annotation conversion, followed by model configuration, transfer learning, GPU-accelerated training, and performance evaluation.

More importantly, this project demonstrated how modern deep learning techniques can be integrated with traditional computer vision methods to develop a complete real-world application capable of food segmentation and calorie estimation.

---

## 4 Nutritional Information Retrieval

### 4.1 Problem Statement

The YOLOv8-Seg model detects food items and generates segmentation masks but does not provide nutritional information such as calories, proteins, carbohydrates, or fats. Since PlateCalc estimates calorie intake, an external nutritional database is required.

To address this limitation, the USDA FoodData Central API was integrated to retrieve standardized nutritional values for each detected food item.

### 4.2 USDA FoodData Central API

The USDA FoodData Central API provides nutritional information for thousands of food items, including energy, proteins, fats, carbohydrates, vitamins, and minerals.

For this project, only the **Energy (Calories per 100 g)** value is extracted, as it is sufficient for calorie estimation.

### 4.3 Food Name Mapping

The class names in FoodSeg103 do not always exactly match the food names available in the USDA database. For example, classes such as *Chicken Duck* or *Chicken Steak* are not available as individual entries.

To overcome this, the detected class name is used as the search query, and the first result containing valid energy information is selected. Since similar food preparations have comparable calorie values, this approximation provides sufficiently accurate nutritional estimates.

### 4.4 Nutrition Retrieval Pipeline

Figure 2 illustrates the process of retrieving nutritional information after food detection.

![Figure 2: Nutrition retrieval pipeline.](images/fig2_nutrition_retrieval.png)

*Figure 2: Nutrition retrieval pipeline.*

During inference, YOLO predicts the food categories while the USDA API provides the corresponding calories per 100 grams. These values are later combined with the estimated food weight to compute the final calorie content.

### 4.5 Key Learnings

This module introduced several practical software engineering concepts, including:

- REST API integration
- HTTP requests using Python
- JSON response parsing
- Data filtering and validation
- Dictionary-based data organization

---

## 5 Quantity Estimation

### 5.1 Problem Statement

Nutritional databases report calories per **100 grams**, whereas the segmentation model only predicts food categories and pixel-level masks. Therefore, food quantity must first be estimated before calorie computation.

### 5.2 Food Categorization

To simplify quantity estimation, detected foods are divided into two categories.

#### 5.2.1 Countable Foods

Foods such as apples, bananas, and eggs can be counted directly from the segmentation output.

$$Weight = Number\ of\ Objects \times Average\ Weight$$

The average weight of each food item is obtained from publicly available nutritional references.

#### 5.2.2 Area-Based Foods

Foods such as rice, pasta, noodles, fries, and salads cannot be counted individually. Instead, their segmented area is used to estimate their physical quantity.

![Figure 3: Quantity estimation for area-based foods.](images/fig3_area_based_quantity.png)

*Figure 3: Quantity estimation for area-based foods.*

### 5.3 Heuristic Assumptions

Since PlateCalc estimates food quantity using only a single RGB image, several assumptions are made.

| Parameter        | Value       |
|------------------|-------------|
| Image Resolution | 1920 × 1080 |
| Camera Height    | 30 cm       |
| Camera Angle     | 60°         |
| Plate Diameter   | 25 cm       |
| Plate Coverage   | 50%         |

*Table 4: Image acquisition assumptions.*

### 5.4 Surface Area Estimation

To estimate the real-world surface area of a food item, a pixel-to-centimeter conversion factor was derived using the image acquisition assumptions listed in Table 4.

The following assumptions were made:

- Plate diameter = **25 cm**
- Image resolution = **1920 × 1080**
- Plate occupies approximately **50%** of the image width

Therefore, the plate appears approximately **960 pixels** wide in the original image. Comparing the known plate dimensions with its size in the image gives a pixel-to-centimeter scale of

$$Scale = \frac{25}{960} \approx 0.026\ \text{cm/pixel}$$

which corresponds to

$$Area_{pixel} = Scale^2 \approx 0.000678\ \text{cm}^2/\text{pixel}.$$

Since YOLO performs inference on resized images of **640 × 640**, the effective surface area represented by each segmented pixel becomes

$$Area_{pixel} \approx 0.00610\ \text{cm}^2/\text{pixel}.$$

Thus, the estimated surface area of a detected food item is computed as

$$\boxed{SurfaceArea = PixelArea \times 0.00610}$$

where *PixelArea* represents the total number of pixels belonging to the segmented food mask.

### 5.5 Weight Estimation

The estimated food weight is calculated using

$$Weight = Volume \times Density$$

where density values are obtained from publicly available food references.

### 5.6 Future Improvements

The current implementation relies on heuristic assumptions due to the absence of depth information. Future work may integrate:

- Monocular depth estimation
- RGB-D cameras
- Stereo vision systems

---

## 6 Calorie Estimation

### 6.1 Calorie Computation

After estimating the food weight and retrieving its nutritional information, the calorie contribution of each food item is calculated as

$$Calories = \frac{EstimatedWeight \times Calories_{100g}}{100}$$

The total calorie content of the meal is obtained by summing the calories of all detected food items.

### 6.2 Calorie Estimation Pipeline

Figure 4 summarizes the complete calorie estimation process.

![Figure 4: Complete calorie estimation pipeline.](images/fig4_calorie_pipeline.png)

*Figure 4: Complete calorie estimation pipeline.*

### 6.3 Sources of Estimation Error

The overall estimation accuracy may be affected by:

- Variations in camera angle and distance.
- Differences in plate size.
- Approximate food height assumptions.
- Food density approximations.
- Segmentation inaccuracies.
- Closest-match nutritional values returned by the USDA API.

### 6.4 Key Learnings

This stage extended beyond computer vision by integrating deep learning with external data sources and heuristic modeling. It provided practical experience with REST APIs, JSON parsing, heuristic estimation, and end-to-end system integration, demonstrating how multiple technologies can be combined to solve a real-world calorie estimation problem.

---

## 7 Project Learnings

Building PlateCalc was much more than training a segmentation model. The project required combining concepts from computer vision, deep learning, image processing, software engineering, and heuristic modeling to solve an end-to-end real-world problem. Throughout the development process, I gained practical experience in the following areas.

In addition to traditional learning resources, I also used tools like ChatGPT to explore concepts more deeply, understand alternative approaches, debug issues, and occasionally generate or refine code. This accelerated my learning process and exposed me to multiple approaches for solving engineering problems.

### 7.1 Computer Vision

- Understanding the differences between image classification, object detection, semantic segmentation, and instance segmentation.
- Working with pixel-level segmentation masks and converting raster masks into YOLO polygon annotations.
- Understanding how digital images are represented as multidimensional arrays in RGB and grayscale formats.
- Using segmentation masks for pixel area estimation instead of relying on bounding boxes.

### 7.2 Deep Learning

- Training and fine-tuning a YOLOv8 segmentation model using transfer learning.
- Understanding the high-level YOLOv8 architecture, including the Backbone, Neck, Detection Head, and Segmentation Head.
- Preparing datasets for YOLO by generating annotation files and configuring `data.yaml`.
- Working with pretrained weights, training epochs, checkpoints, and GPU-based training using Google Colab.

### 7.3 Image Processing

- Working with OpenCV for contour extraction and mask processing.
- Generating binary masks from semantic segmentation labels.
- Understanding grayscale images, binary images, pixel values (0, 1, 255), and image data types (`uint8`).
- Performing pixel-based area estimation from segmentation outputs.

### 7.4 Software Engineering

- Designing a modular processing pipeline where each component performs a single responsibility.
- Organizing the project into independent modules for inference, preprocessing, nutrition retrieval, heuristics, and calorie computation.
- Integrating multiple libraries and external services into a single workflow.

### 7.5 API Integration

- Learning how REST APIs work using Python.
- Sending HTTP GET requests using the `requests` library.
- Parsing JSON responses and extracting relevant information.
- Handling imperfect search results and mapping detected food classes to appropriate nutritional data.

### 7.6 Heuristic Modeling

- Designing separate estimation strategies for countable and area-based foods.
- Applying engineering assumptions to estimate weight from segmentation masks.
- Understanding the relationship between projected pixel area, estimated volume, density, and food weight.
- Evaluating the trade-off between computational simplicity and estimation accuracy.

### 7.7 Libraries and Technologies Used

| Category               | Tools & Technologies                          |
|------------------------|-----------------------------------------------|
| Deep Learning          | Ultralytics YOLOv8, PyTorch, Google Colab     |
| Computer Vision        | OpenCV, NumPy                                 |
| API & Data Processing  | Requests, JSON, Python Dictionaries           |
| Dataset                | FoodSeg103, USDA FoodData Central API         |

*Table 5: Libraries and Technologies Used.*

### 7.8 Reflection

One of the biggest takeaways from this project was understanding that solving a practical AI problem involves much more than training a neural network. Accurate calorie estimation required integrating deep learning predictions with classical image processing, external nutritional databases, and carefully designed heuristic models.

Additionally, leveraging tools like ChatGPT played a supportive role in the learning process by helping clarify concepts, suggest alternative implementations, and assist with debugging and code generation. This project strengthened my understanding of how multiple technologies — and different learning approaches — can work together to build a complete end-to-end intelligent system.
