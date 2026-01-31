# Image Classification System Tasks

- [x] **Project Setup**
  - [x] Initialize project structure
  - [x] Create virtual environment setup (requirements.txt)
  - [x] Create Docker configuration (Dockerfile, docker-compose.yml)

- [x] **Data Pipeline**
  - [x] Implement data download and extraction (`src/preprocess.py`)
  - [x] Implement data splitting (80% train, 20% val)
  - [x] create PyTorch datasets and dataloaders (`src/train.py`)

- [x] **Model Development**
  - [x] Implement MobileNetV2 transfer learning architecture
  - [x] Create training loop with validation
  - [x] Implement model checkpointing and artifact saving

- [x] **API Development**
  - [x] Create FastAPI application (`src/api.py`)
  - [x] Implement model loading and inference logic
  - [x] specificy API endpoints (`/predict`, `/health`)

- [x] **Deployment & Documentation**
  - [x] Containerize application
  - [x] Write usage instructions (README.md)
  - [x] Add automated tests (Optional - Skipped for mandatory requirements)
