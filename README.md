# End-to-End Image Classification System

This project implements a complete machine learning pipeline for image classification, including data preprocessing, model training (transfer learning with MobileNetV2), evaluation, and deployment as a containerized REST API.

## Project Structure

- `data/`: Processed training and validation data.
- `model/`: Trained model artifacts.
- `results/`: Evaluation metrics.
- `src/`: Source code for the pipeline.
- `Dockerfile`: Container definition for the API.
- `docker-compose.yml`: Service orchestration.

## Getting Started

1.  **Environment Setup**:
    Copy `.env.example` to `.env`:
    ```bash
    cp .env.example .env
    ```

2.  **Run with Docker Compose**:
    ```bash
    docker-compose up --build
    ```
    The API will be available at `http://localhost:8000`.

## Pipelines

- **Preprocessing**: `python src/preprocess.py` - Downloads and prepares the Caltech-101 dataset.
- **Training**: `python src/train.py` - Trains the model and saves it to `model/`.
- **Evaluation**: `python src/evaluate.py` - Calculates metrics and saves to `results/metrics.json`.

## API Endpoints

- `POST /predict`: Upload an image to get a classification.
- `GET /health`: Check service health.

## Environment Variables

The application uses the following environment variables (defined in `.env`):

- `API_PORT=8000`: Port where the API service runs.
- `MODEL_PATH=model/image_classifier.pth`: Path to the trained model artifact.

## Example API Usage

**Health check:**
```bash
curl http://localhost:8000/health
```

**Prediction:**
```bash
curl -X POST http://localhost:8000/predict -F "file=@sample.jpg"
```

## Error Handling

- If no file is uploaded, the API returns:
  ```json
  {"error": "No file uploaded"}
  ```
- If a non-image file is uploaded, the API returns:
  ```json
  {"error": "Invalid image file"}
  ```

## Model Choice

**MobileNetV2** was chosen for its balance between accuracy and efficiency, making it suitable for deployment in a containerized REST API. It offers a lightweight architecture ideal for inference on CPU-limited environments while maintaining competitive accuracy on ImageNet-derived datasets.
