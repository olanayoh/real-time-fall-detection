# Real-Time Fall Detection Algorithm

This project implements the "Enhancing Elderly Care: Efficient and Reliable Real-Time Fall Detection Algorithm" by Yue Wang and Tiantai Deng. The goal is to accurately detect falls using video analysis, focusing on elderly care applications.

## Overview

The fall detection system uses a dual-stage classifier to identify falls from video streams in real-time. The pipeline processes video frames to extract features, which are then used by a trained Random Forest model to make predictions.

## About Dataset

Video demo - [Fall (self-recorded)](self_rec.mp4) & [Non-fall (URFD)](urfd.mp4)

Dataset - [UR Fall Detection Dataset](http://fenix.ur.edu.pl/mkepski/ds/uf.html)

Dataset - [UR Fall Detection Dataset](https://www.kaggle.com/datasets/tuyenldvn/falldataset-imvia

Dataset source: Bogdan Kwolek, Michal Kepski, Human fall detection on embedded platform using depth maps and wireless accelerometer, Computer Methods and Programs in Biomedicine, Volume 117, Issue 3, December 2014, Pages 489-501, ISSN 0169-2607

## Features

- **Real-Time Processing**: Efficiently analyzes video streams frame by frame.
- **Pose Estimation**: Utilizes MediaPipe for detecting human poses.
- **Feature Extraction**: Calculates features such as contour dimensions, aspect ratio, centroid height, and vertical velocity.
- **Machine Learning**: Employs a Random Forest classifier trained on the UR Fall Dataset.

## Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd fall-detection
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download pre-trained models:**
   - Place the `rf_combined_dataset.joblib` model in the `model/` directory.

## Usage

1. **Prepare video data**: Ensure your video files are in the `processed_dataset/fall/` directory.

2. **Run the detection script:**
   ```bash
   python fall_detection.py
   ```

3. **Output**: The script will display video frames with annotated detections and predictions.

## Code Structure

- **fall_detection.py**: Main script for running the fall detection algorithm.
- **fps.py**: Utility for calculating frames per second.
- **thread_utils.py**: Provides `FileVideoStream` for efficient frame reading.
- **model/**: Contains the pre-trained Random Forest model.

## Methodology

1. **Frame Processing**: Video frames are captured and resized.
2. **Pose Detection**: MediaPipe estimates the human pose landmarks.
3. **Feature Extraction**: Calculates relevant features for fall detection.
4. **Classification**: The Random Forest model predicts the likelihood of a fall.

## Results

- **Performance Metrics**: Achieved high accuracy on the UR Fall Dataset.
- **Real-Time Detection**: Capable of processing video streams at efficient frame rates.

## Future Work

- Improve model accuracy with additional training data.
- Extend functionality to detect other types of activities.
- Integrate alerts or notifications for detected falls.

## Acknowledgments

This implementation is based on the research paper by Yue Wang and Tiantai Deng.

## License

This project is licensed under the MIT License.

---

## Disclaimer

Please note that this project is under further development and testing, which means it might contain errors or bugs. I recommend thoroughly testing and adapting it to your specific needs before using it in a production environment.

---