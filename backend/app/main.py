from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel
from typing import List, Optional
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os
import jwt
from datetime import datetime, timedelta
import base64
from sqlalchemy.orm import Session

# Import database models and utilities
from app.utils.db import get_db, Base, engine
from app.models.user import User
from app.models.sketch_chat import SketchChat, SketchMessage
from app.models.text_image_chat import TextImageChat, TextImageMessage
from app.schemas.user import UserCreate, UserResponse
from app.schemas.chat import SketchChatCreate, TextImageChatCreate

# Import routers
from app.routers import sketch_colorization, text_to_image

from dotenv import load_dotenv
import os
# Always load .env from project root, regardless of working directory
dotenv_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../.env'))
load_dotenv(dotenv_path)
# DEBUG: print HF_API_KEY to verify it is loaded (remove after test)
print('HF_API_KEY loaded:', os.environ.get('HF_API_KEY'))

# Create database tables
Base.metadata.create_all(bind=engine)

# Initialize FastAPI app
app = FastAPI(title="Cartoon Sketch Colorization API")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# JWT Configuration
SECRET_KEY = "your-secret-key"  # In production, use a secure key stored in environment variables
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24  # 1 day

# OAuth2 scheme for token authentication
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

# Load the pix2pix generator model
try:
    generator = tf.keras.models.load_model(r'D:/farhan/CS/fyp/pix2pix_generator.h5', compile=False)
    print(f"Model loaded successfully from D:/farhan/CS/fyp/pix2pix_generator.h5")
except Exception as e:
    print(f"Error loading model: {e}")
    generator = None

# Authentication helper functions
def create_access_token(data: dict, expires_delta: Optional[timedelta] = None):
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

def get_current_user(db: Session = Depends(get_db)):
    # For development purposes, we'll just return the first user or create one if none exists
    user = db.query(User).first()
    if user is None:
        # Create a mock user for development
        user = User(
            username="dev_user",
            email="dev@example.com"
        )
        user.set_password("password123")
        db.add(user)
        db.commit()
        db.refresh(user)
    return user

# Image processing functions

# Auth routes
class Token(BaseModel):
    access_token: str
    token_type: str
    user_id: str
    username: str

@app.post("/token", response_model=Token)
async def login_for_access_token(form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == form_data.username).first()
    if not user or not user.verify_password(form_data.password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": str(user.id)}, expires_delta=access_token_expires
    )
    
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "user_id": str(user.id),
        "username": user.username
    }

@app.post("/register", response_model=UserResponse)
async def register_user(user_data: UserCreate, db: Session = Depends(get_db)):
    # Check if email already exists
    existing_user = db.query(User).filter(User.email == user_data.email).first()
    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered"
        )
    
    # Create new user
    new_user = User(
        username=user_data.username,
        email=user_data.email
    )
    new_user.set_password(user_data.password)
    
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    
    return UserResponse(
        id=str(new_user.id),
        username=new_user.username,
        email=new_user.email
    )

# User routes
@app.get("/users/me", response_model=UserResponse)
async def read_users_me(current_user: User = Depends(get_current_user)):
    return UserResponse(
        id=str(current_user.id),
        username=current_user.username,
        email=current_user.email
    )

# Sketch colorization routes
class ColorizeResponse(BaseModel):
    colorized_image: str  # Base64 encoded image

@app.post("/colorize", response_model=ColorizeResponse)
async def colorize_sketch(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    if not generator:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Read and preprocess the image
        contents = await file.read()
        # preprocess_image removed; use direct loading as in test.py
        image = tf.io.decode_png(contents, channels=3)
        image = tf.image.resize(image, (256, 256))
        image = tf.cast(image, tf.float32) / 127.5 - 1
        image = np.expand_dims(image, axis=0)
        
        # Generate colorized image
        generated_image = generator(image, training=False)
        
        # No postprocessing
        return {"output_tensor": generated_image[0].numpy().tolist()}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

# Sketch chat routes
@app.post("/sketch-chats", response_model=dict)
async def create_sketch_chat(
    chat_data: SketchChatCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    new_chat = SketchChat(
        title=chat_data.title,
        user_id=current_user.id
    )
    
    db.add(new_chat)
    db.commit()
    db.refresh(new_chat)
    
    return {
        "id": str(new_chat.id),
        "title": new_chat.title,
        "created_at": new_chat.created_at
    }

@app.get("/sketch-chats", response_model=List[dict])
async def get_sketch_chats(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    chats = db.query(SketchChat).filter(SketchChat.user_id == current_user.id).all()
    return [
        {
            "id": str(chat.id),
            "title": chat.title,
            "created_at": chat.created_at
        }
        for chat in chats
    ]

@app.post("/sketch-chats/{chat_id}/messages", response_model=dict)
async def add_sketch_message(
    chat_id: str,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    # Verify chat exists and belongs to user
    chat = db.query(SketchChat).filter(SketchChat.id == chat_id, SketchChat.user_id == current_user.id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    
    try:
        # Read and preprocess the image
        contents = await file.read()
        # preprocess_image removed; use direct loading as in test.py
        image = tf.io.decode_png(contents, channels=3)
        image = tf.image.resize(image, (256, 256))
        image = tf.cast(image, tf.float32) / 127.5 - 1  # Normalize to [-1, 1]
        image = np.expand_dims(image, axis=0)
        
        # Generate colorized image
        generated_image = generator(image, training=False)
        
        # No postprocessing, no saving colorized_bytes (removed)
        
        # Save original sketch
        sketch_filename = f"sketch_{chat_id}_{datetime.now().timestamp()}.png"
        sketch_path = os.path.join("uploads", sketch_filename)
        os.makedirs("uploads", exist_ok=True)
        with open(sketch_path, "wb") as f:
            f.write(contents)
        
        # Create message in database
        new_message = SketchMessage(
            chat_id=chat_id,
            input_image=sketch_path,
            created_at=datetime.now(),
        )
        db.add(new_message)
        db.commit()
        db.refresh(new_message)
        
        # Postprocess generated image to PNG base64 for frontend display
        import io
        from PIL import Image
        import base64
        output_img = (generated_image[0] + 1) * 127.5  # Denormalize to [0, 255]
        output_img = output_img.numpy().astype("uint8")
        img_pil = Image.fromarray(output_img)
        buffer = io.BytesIO()
        img_pil.save(buffer, format="PNG")
        base64_output = base64.b64encode(buffer.getvalue()).decode("utf-8")

        return {
            "id": str(new_message.id),
            "output_image": f"data:image/png;base64,{base64_output}",
            "created_at": new_message.created_at
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

@app.get("/sketch-chats/{chat_id}/messages", response_model=List[dict])
async def get_sketch_messages(
    chat_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    # Verify chat exists and belongs to user
    chat = db.query(SketchChat).filter(SketchChat.id == chat_id, SketchChat.user_id == current_user.id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    
    messages = db.query(SketchMessage).filter(SketchMessage.chat_id == chat_id).all()
    
    result = []
    for message in messages:
        # Read images and convert to base64
        try:
            with open(message.input_image, "rb") as f:
                input_bytes = f.read()
                base64_input = base64.b64encode(input_bytes).decode('utf-8')
            
            result.append({
                "id": str(message.id),
                "input_image": f"data:image/png;base64,{base64_input}",
                "created_at": message.created_at
            })
        except Exception as e:
            # Skip if file not found
            print(f"Error reading message files: {e}")
    
    return result

# Text to image routes (placeholder - would integrate with Hugging Face model in production)
@app.post("/text-to-image", response_model=dict)
async def generate_image_from_text(
    prompt: str,
    current_user: User = Depends(get_current_user)
):
    # This is a placeholder. In a real app, you would integrate with a text-to-image model
    # For now, we'll return a placeholder image
    
    # Create a simple colored image as placeholder
    width, height = 512, 512
    color = (100, 150, 200)  # RGB color
    image = Image.new('RGB', (width, height), color)
    
    # Add text to the image
    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(image)
    text = f"Generated from: {prompt}"
    draw.text((20, height//2), text, fill=(255, 255, 255))
    
    # Convert to bytes
    img_byte_arr = io.BytesIO()
    image.save(img_byte_arr, format='PNG')
    img_byte_arr.seek(0)
    
    # Encode as base64
    base64_image = base64.b64encode(img_byte_arr.getvalue()).decode('utf-8')
    
    return {
        "generated_image": f"data:image/png;base64,{base64_image}",
        "prompt": prompt
    }

# Include routers
app.include_router(sketch_colorization.router)
app.include_router(text_to_image.router)

# Root endpoint
@app.get("/")
async def root():
    return {"message": "Welcome to Cartoon Sketch Colorization API"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
