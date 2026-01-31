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
