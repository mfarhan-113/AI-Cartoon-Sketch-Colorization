# 3D Cartoon Sketch Colorization

A modern 3D web application that transforms black and white cartoon sketches into vibrant colored images using a pix2pix GAN model and generates images from text descriptions with a ChatGPT-like interface.

## Features

- **Sketch Colorization**: Transform black and white sketches into vibrant colored images using a pix2pix GAN model
- **Text to Image Generation**: Generate images from text descriptions using a text-to-image model
- **ChatGPT-like Interface**: Familiar chat-like interface for both modes with history tracking
- **3D Elements**: Modern 3D design with interactive elements throughout the application
- **User Authentication**: Secure login and registration with Google authentication support
- **Profile Management**: User profile with customization options

## Technology Stack

### Frontend
- **React.js**: Modern UI library for building the user interface
- **Three.js**: 3D graphics library for creating immersive 3D elements
- **React Router**: For navigation between pages
- **Styled Components**: For component-based styling
- **Framer Motion**: For smooth animations
- **Axios**: For API communication
- **Firebase**: For Google authentication

### Backend
- **FastAPI**: High-performance Python web framework
- **SQLAlchemy**: ORM for database operations
- **TensorFlow**: For serving the pix2pix model
- **JWT**: For secure authentication
- **SQLite**: For development database (can be switched to PostgreSQL for production)

## Project Structure

```
fyp/
├── frontend/             # React frontend application
│   ├── src/
│   │   ├── components/    # Reusable UI components
│   │   ├── pages/         # Page components
│   │   ├── context/       # React context providers
│   │   ├── services/      # API services
│   │   ├── assets/        # Static assets
│   │   ├── hooks/         # Custom React hooks
│   │   └── utils/         # Utility functions
│   └── public/            # Public assets
│
├── backend/              # FastAPI backend application
│   ├── app/
│   │   ├── models/        # Database models
│   │   ├── routers/       # API routes
│   │   ├── schemas/       # Pydantic schemas
│   │   ├── services/      # Business logic
│   │   └── utils/         # Utility functions
│   └── uploads/           # Uploaded and generated images
│
├── pix2pix_generator.h5  # Pre-trained pix2pix model
└── requirements.txt      # Python dependencies
```

## Setup and Installation

### Prerequisites
- Node.js (v14+)
- Python (v3.8+)
- pip

### Backend Setup

1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the FastAPI server:
   ```bash
   cd backend
   uvicorn app.main:app --reload
   ```
   The API will be available at http://localhost:8000

### Frontend Setup

1. Install Node.js dependencies:
   ```bash
   cd frontend
   npm install
   ```

2. Run the React development server:
   ```bash
   npm start
   ```
   The application will be available at http://localhost:3000

## Usage

### Sketch Colorization

1. Log in to your account
2. Navigate to the Sketch Colorization page
3. Create a new chat or select an existing one
4. Upload a black and white sketch
5. Wait for the model to process and colorize your sketch
6. Download the colorized image

### Text to Image Generation

1. Log in to your account
2. Navigate to the Text to Image page
3. Create a new chat or select an existing one
4. Enter a text prompt describing the image you want to generate
5. Wait for the model to generate the image
6. Download the generated image

## Model Information

### pix2pix_generator.h5

The sketch colorization feature uses a pre-trained pix2pix GAN model. This model has been trained on a dataset of cartoon sketches and their colored versions to learn the mapping from black and white sketches to colorized images.

## API Documentation

The API documentation is available at `/docs` when running the FastAPI server locally.

## Environment Variables

Create a `.env` file in the project root (and optionally `frontend/.env`) and set:

```
# Backend
DATABASE_URL=sqlite:///./backend/app.db
JWT_SECRET=replace_with_strong_secret
ACCESS_TOKEN_EXPIRE_MINUTES=1440

# Hugging Face (optional if using HF models)
HF_HOME=.cache/huggingface
HF_TOKEN=your_token_if_needed

# Frontend (example)
REACT_APP_API_BASE=http://localhost:8000
REACT_APP_FIREBASE_API_KEY=your_firebase_api_key
```

Never commit actual secrets; `.env` is gitignored.

## Run Everything Together

You can start both backend and frontend via the helper script:

```bash
python start.py
```

This launches FastAPI on `http://localhost:8000` and the React app on `http://localhost:3000`.

## REST API Overview

Base URL: `http://localhost:8000`

- **Auth** (`backend/app/routers/auth.py`):
  - `POST /auth/register` → create user
  - `POST /auth/token` → login, returns JWT
  - `POST /auth/google-login` → demo Google login

- **Sketch Colorization** (`backend/app/routers/sketch_colorization.py`):
  - `POST /sketch/colorize` → upload sketch image, returns colorized result

- **Text-to-Image** (`backend/app/routers/text_to_image.py`):
  - `POST /text-to-image/generate` → prompt → image

Interactive Swagger docs: `http://localhost:8000/docs`

## Models and Weights

- `pix2pix_generator.h5` is used at inference time for sketch→color.
- Large files (>100MB) should use Git LFS. If your model exceeds GitHub limits, run:

```bash
git lfs install
git lfs track "*.h5"
git add .gitattributes
```

## Training (optional)

The notebooks `sketch2color.ipynb` and `sketch2color_multimodal_train.ipynb` contain end‑to‑end training.

High‑level steps:

1. Prepare dataset of paired images (sketch | color) or separate folders.
2. Preprocess to 256×256, normalize to [-1, 1].
3. Train pix2pix generator/discriminator; save only the generator for inference.
4. Validate on held‑out sketches; export final `pix2pix_generator.h5`.

## Datasets

- Example folders exist under `archive/data/` for historical samples.
- You can test with `test_color/` and `text_sketch/` images.

## Frontend Notes

- Located at `frontend/` (React + Three.js).
- Configure API base via `REACT_APP_API_BASE`.
- Firebase config can be placed in `frontend/.env` if using Google auth.

## Troubleshooting

- TensorFlow/PyTorch CPU wheels are used by default in `requirements.txt`.
- Windows long path issues: enable long paths or keep project path short.
- If models fail to load, verify file paths and that the generator file is present.
- For large images, ensure sufficient RAM; resize to 256×256 as per model requirements.

## License

This project is licensed under the MIT License.
