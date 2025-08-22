from fastapi import APIRouter, Depends, HTTPException, status, UploadFile, File, Request
from sqlalchemy.orm import Session
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os
import base64
from datetime import datetime
from typing import List
import sys

from app.utils.db import get_db
from app.models.user import User
from app.models.sketch_chat import SketchChat, SketchMessage
from app.schemas.chat import SketchChatCreate, SketchChatResponse, SketchMessageResponse

# Print debug information about paths
print("\n==== SKETCH COLORIZATION MODULE INITIALIZATION ====\n")
print(f"Current working directory: {os.getcwd()}")
print(f"Python path: {sys.path}")
print(f"__file__: {__file__}")

# Load the model using the EXACT same path as test.py
MODEL_PATH = r'd:/farhan/CS/fyp/pix2pix_generator.h5'
try:
    generator = tf.keras.models.load_model(MODEL_PATH, compile=False)
    print(f"Model loaded successfully from {MODEL_PATH}")
except Exception as e:
    print(f"Error loading model: {e}")
    generator = None

# Set up router with prefix
router = APIRouter(
    prefix="/sketch-chats",
    tags=["sketch-colorization"],
    responses={401: {"description": "Unauthorized"}},
)

# Dependency for getting the current user
async def get_current_user(db: Session = Depends(get_db)):
    # This is a simplified version for development - accepts any token
    # For this demo, we'll just return a mock user or create one if none exists
    user = db.query(User).first()
    if not user:
        # Create a mock user for development
        user = User(
            username="dev_user",
            email="dev@example.com",
            hashed_password="mock_hashed_password"
        )
        db.add(user)
        db.commit()
        db.refresh(user)
    return user

# Direct colorization endpoint (without saving to chat)
@router.post("/colorize", response_model=dict)
async def colorize_sketch(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    try:
        # Read and preprocess the sketch
        contents = await file.read()
        image = tf.io.decode_png(contents, channels=3)
        image = tf.image.resize(image, (256, 256))
        image = tf.cast(image, tf.float32) / 127.5 - 1
        image = tf.expand_dims(image, axis=0)

        # Generate output
        generated_image = generator(image, training=False)
        
        # Auto-create a new chat with the image filename as title
        filename = file.filename or "Untitled Sketch"
        chat_title = filename.split('.')[0]  # Remove extension
        
        # Create new chat
        new_chat = SketchChat(
            title=chat_title,
            user_id=current_user.id
        )
        db.add(new_chat)
        db.commit()
        db.refresh(new_chat)
        
        # Save images
        os.makedirs("uploads", exist_ok=True)
        sketch_filename = f"sketch_{new_chat.id}_{datetime.now().timestamp()}.png"
        sketch_path = os.path.join("uploads", sketch_filename)
        
        # Save input sketch
        with open(sketch_path, "wb") as f:
            # Rewind the file-like object
            await file.seek(0)
            f.write(await file.read())
        
        # Process and save output image
        colorized_bytes = (tf.cast((generated_image[0] + 1) * 127.5, tf.uint8).numpy())
        colorized_image = Image.fromarray(colorized_bytes)
        colorized_filename = f"colorized_{new_chat.id}_{datetime.now().timestamp()}.png"
        colorized_path = os.path.join("uploads", colorized_filename)
        colorized_image.save(colorized_path)
        
        # Create message in DB
        new_message = SketchMessage(
            chat_id=str(new_chat.id),
            input_image=sketch_path,
            output_image=colorized_path
        )
        db.add(new_message)
        db.commit()
        db.refresh(new_message)
        
        # Encode for response
        with open(sketch_path, "rb") as f:
            input_bytes = f.read()
            base64_input = base64.b64encode(input_bytes).decode('utf-8')
            
        with open(colorized_path, "rb") as f:
            output_bytes = f.read()
            base64_output = base64.b64encode(output_bytes).decode('utf-8')
            
        return {
            "chat_id": str(new_chat.id),
            "chat_title": new_chat.title,
            "message_id": str(new_message.id),
            "input_image": f"data:image/png;base64,{base64_input}",
            "output_image": f"data:image/png;base64,{base64_output}"
        }
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"Error in colorize_sketch: {str(e)}\n{error_details}")
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

# Chat endpoints
@router.post("", response_model=dict)
async def create_sketch_chat(
    chat_data: SketchChatCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    new_chat = SketchChat(
        title=chat_data.title or "Untitled Sketch Chat",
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

# Get all chats for the current user
@router.get("", response_model=List[dict])
async def get_sketch_chats(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    # Order by created_at descending to show newest chats first
    chats = db.query(SketchChat).filter(SketchChat.user_id == current_user.id).order_by(SketchChat.created_at.desc()).all()
    return [
        {
            "id": str(chat.id),
            "title": chat.title,
            "created_at": chat.created_at
        }
        for chat in chats
    ]

# Get a single chat by ID (must belong to user)
@router.get("/{chat_id}", response_model=dict)
async def get_sketch_chat(
    chat_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    chat = db.query(SketchChat).filter(
        SketchChat.id == chat_id,
        SketchChat.user_id == current_user.id
    ).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    return {
        "id": str(chat.id),
        "title": chat.title,
        "created_at": chat.created_at
    }

# Delete a chat (and its messages)
@router.delete("/{chat_id}")
async def delete_sketch_chat(
    chat_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    chat = db.query(SketchChat).filter(
        SketchChat.id == chat_id,
        SketchChat.user_id == current_user.id
    ).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    db.delete(chat)
    db.commit()
    return {"message": "Chat deleted successfully"}

# Add a message (sketch + generated image) to a chat
@router.post("/{chat_id}/messages", response_model=dict)
async def add_sketch_message(
    chat_id: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    # Verify chat exists and belongs to user
    chat = db.query(SketchChat).filter(
        SketchChat.id == chat_id,
        SketchChat.user_id == current_user.id
    ).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    if not generator:
        raise HTTPException(status_code=500, detail="Model not loaded")
    try:
        contents = await file.read()
        # Preprocess
        image = tf.io.decode_png(contents, channels=3)
        image = tf.image.resize(image, (256, 256))
        image = tf.cast(image, tf.float32) / 127.5 - 1
        image = tf.expand_dims(image, axis=0)
        generated_image = generator(image, training=False)
        # Save images
        os.makedirs("uploads", exist_ok=True)
        sketch_filename = f"sketch_{chat_id}_{datetime.now().timestamp()}.png"
        sketch_path = os.path.join("uploads", sketch_filename)
        with open(sketch_path, "wb") as f:
            f.write(contents)
        colorized_bytes = (tf.cast((generated_image[0] + 1) * 127.5, tf.uint8).numpy())
        colorized_image = Image.fromarray(colorized_bytes)
        colorized_filename = f"colorized_{chat_id}_{datetime.now().timestamp()}.png"
        colorized_path = os.path.join("uploads", colorized_filename)
        colorized_image.save(colorized_path)
        # Create message in DB
        new_message = SketchMessage(
            chat_id=chat_id,
            input_image=sketch_path,
            output_image=colorized_path
        )
        db.add(new_message)
        db.commit()
        db.refresh(new_message)
        
        # Encode for response
        with open(sketch_path, "rb") as f:
            input_bytes = f.read()
            base64_input = base64.b64encode(input_bytes).decode('utf-8')
            
        with open(colorized_path, "rb") as f:
            output_bytes = f.read()
            base64_output = base64.b64encode(output_bytes).decode('utf-8')
            
        return {
            "id": str(new_message.id),
            "input_image": f"data:image/png;base64,{base64_input}",
            "output_image": f"data:image/png;base64,{base64_output}",
            "created_at": new_message.created_at
        }
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"Error in add_sketch_message: {str(e)}\n{error_details}")
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

# Get all messages for a chat (must belong to user)
@router.get("/{chat_id}/messages", response_model=List[dict])
async def get_sketch_messages(
    chat_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    chat = db.query(SketchChat).filter(
        SketchChat.id == chat_id,
        SketchChat.user_id == current_user.id
    ).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    messages = db.query(SketchMessage).filter(SketchMessage.chat_id == chat_id).all()
    result = []
    for message in messages:
        try:
            with open(message.input_image, "rb") as f:
                input_bytes = f.read()
                base64_input = base64.b64encode(input_bytes).decode('utf-8')
            with open(message.output_image, "rb") as f:
                output_bytes = f.read()
                base64_output = base64.b64encode(output_bytes).decode('utf-8')
            result.append({
                "id": str(message.id),
                "input_image": f"data:image/png;base64,{base64_input}",
                "output_image": f"data:image/png;base64,{base64_output}",
                "created_at": message.created_at
            })
        except Exception as e:
            print(f"Error reading message files: {e}")
    return result
