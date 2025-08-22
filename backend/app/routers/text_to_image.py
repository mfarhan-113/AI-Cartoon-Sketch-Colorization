from fastapi import APIRouter, Depends, HTTPException, status, UploadFile, File, Form
from sqlalchemy.orm import Session
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageEnhance
import io
import os
import base64
import random
import logging
import time
import torch
from datetime import datetime
from typing import List, Optional, Any, Dict
import numpy as np
from diffusers import StableDiffusionPipeline
import torch

# Database models and schemas
from app.models.text_image_chat import TextImageChat, TextImageMessage
from app.models.user import User
from app.schemas.chat import TextImageChatCreate, TextImageMessageCreate, TextImageChatResponse, TextImageMessageResponse
from app.utils.db import get_db, SessionLocal

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize router
router = APIRouter(prefix="/text-to-image", tags=["text-to-image"])

# Global variable to store the model
_image_generation_model = None

def get_image_generation_model() -> Any:
    """
    Get or initialize a simple image generation model that works on CPU.
    This version uses a lightweight model that's more suitable for CPU.
    """
    global _image_generation_model
    
    if _image_generation_model is not None:
        logger.info("Using cached model")
        return _image_generation_model
    
    if not DIFFUSERS_AVAILABLE:
        logger.warning("Diffusers not available, using fallback image generation")
        return None
    
    try:
        # Force CPU usage
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
        torch.backends.cudnn.benchmark = False
        
        # Set device to CPU
        device = torch.device("cpu")
        logger.info(f"Using device: {device}")
        
        # Configure environment for CPU
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        
        # Configure CPU threads
        num_threads = max(1, os.cpu_count() // 2)
        torch.set_num_threads(num_threads)
        os.environ['OMP_NUM_THREADS'] = str(num_threads)
        logger.info(f"Using {num_threads} CPU threads")
        
        # Disable progress bars and warnings
        from diffusers.utils import logging as diffusers_logging
        diffusers_logging.set_verbosity_error()
        diffusers_logging.disable_progress_bar()
        
        # Use a smaller, more reliable model
        model_id = "CompVis/stable-diffusion-v1-4"
        logger.info(f"Using model: {model_id}")
        
        # Initialize the pipeline with CPU-specific settings
        try:
            pipeline = StableDiffusionPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float32,
                safety_checker=None,
                requires_safety_checker=False,
                use_safetensors=False,  # Disable safetensors for better compatibility
                device_map=None,
                low_cpu_mem_usage=True,
                local_files_only=False,  # Force download if not available
                revision="fp16"  # Use FP16 for better performance
            )
        except Exception as e:
            logger.error(f"Error loading model {model_id}: {e}")
            # Try with a different model if the first one fails
            logger.info("Trying alternative model: runwayml/stable-diffusion-v1-5")
            pipeline = StableDiffusionPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                torch_dtype=torch.float32,
                safety_checker=None,
                requires_safety_checker=False,
                use_safetensors=False,
                device_map=None,
                low_cpu_mem_usage=True,
                local_files_only=False
            )
        
        # Move to CPU and configure for inference
        pipeline = pipeline.to(device)
        pipeline.set_progress_bar_config(disable=True)
        
        # Disable gradient computation for model components
        pipeline.unet.requires_grad_(False)
        pipeline.vae.requires_grad_(False)
        pipeline.text_encoder.requires_grad_(False)
        
        # Set to evaluation mode
        pipeline.unet.eval()
        pipeline.vae.eval()
        pipeline.text_encoder.eval()
        
        logger.info("Model loaded successfully in CPU mode")
        _image_generation_model = pipeline
        return _image_generation_model
        
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        logger.exception("Detailed error:")
        return None
        logger.error("Falling back to local image generation")
        return None

# Check if diffusers is available
print("Checking for diffusers package...")
try:
    print("Attempting to import diffusers...")
    import diffusers
    print(f"Diffusers version: {diffusers.__version__}")
    from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
    from diffusers.utils import logging as diffusers_logging
    DIFFUSERS_AVAILABLE = True
    print("Diffusers imported successfully")
except ImportError as e:
    DIFFUSERS_AVAILABLE = False
    print(f"Error importing diffusers: {str(e)}")
    print("Falling back to simple image generation")

# Configure logging
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

if DIFFUSERS_AVAILABLE:
    # Reduce diffusers logging
    diffusers_logging.set_verbosity_error()
    
    # Set device
    device = "cpu"
    logger.info(f"Using device: {device}")

from app.utils.db import get_db
from app.models.user import User
from app.models.text_image_chat import TextImageChat, TextImageMessage
from app.schemas.chat import TextImageChatCreate, TextImageChatResponse, TextImageMessageResponse
from fastapi import Depends, HTTPException, APIRouter
from fastapi.security import OAuth2PasswordBearer

router = APIRouter(
    prefix="/text-to-image",
    tags=["text-to-image"],
    responses={401: {"description": "Unauthorized"}},
)

# Dependency for getting the current user
async def get_current_user(db: Session = Depends(get_db)):
    user = db.query(User).first()
    if not user:
        user = User(
            username="dev_user",
            email="dev@example.com"
        )
        user.set_password("password123")
        db.add(user)
        db.commit()
        db.refresh(user)
    return user

# Chat endpoints
@router.post("/chats/", response_model=TextImageChatResponse)
def create_text_image_chat(
    chat_data: TextImageChatCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Create a new text-to-image chat."""
    try:
        db_chat = TextImageChat(
            user_id=current_user.id,
            title=chat_data.title or f"New Chat {datetime.utcnow().strftime('%Y-%m-%d %H:%M')}"
        )
        db.add(db_chat)
        db.commit()
        db.refresh(db_chat)
        return db_chat
    except Exception as e:
        db.rollback()
        logger.error(f"Error creating chat: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to create chat")

@router.get('/chats', response_model=List[TextImageChatResponse])
async def get_text_image_chats(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    chats = db.query(TextImageChat).filter(
        TextImageChat.user_id == current_user.id
    ).order_by(TextImageChat.created_at.desc()).all()
    
    return [
        {
            'id': str(chat.id),
            'title': chat.title,
            'created_at': chat.created_at,
            'user_id': str(chat.user_id),
            'messages': []
        }
        for chat in chats
    ]

@router.get('/chat/{chat_id}', response_model=List[TextImageMessageResponse])
async def get_text_image_chat_messages(
    chat_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    chat = db.query(TextImageChat).filter(
        TextImageChat.id == chat_id,
        TextImageChat.user_id == current_user.id
    ).first()
    
    if not chat:
        raise HTTPException(status_code=404, detail='Chat not found')
    
    messages = db.query(TextImageMessage).filter(
        TextImageMessage.chat_id == chat_id
    ).order_by(TextImageMessage.created_at).all()
    
    return [
        {
            'id': str(msg.id),
            'prompt': msg.prompt,
            'generated_image': msg.generated_image,
            'created_at': msg.created_at
        }
        for msg in messages
    ]

@router.delete('/chat/{chat_id}')
async def delete_text_image_chat(
    chat_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    chat = db.query(TextImageChat).filter(
        TextImageChat.id == chat_id,
        TextImageChat.user_id == current_user.id
    ).first()
    
    if not chat:
        raise HTTPException(status_code=404, detail='Chat not found')
    
    db.delete(chat)
    db.commit()
    return {'detail': 'Chat deleted successfully'}

async def generate_image_from_text(prompt: str) -> str:
    """
    Generate an image from text using the available model.
    This function serves as a wrapper around the model's image generation.
    
    Args:
        prompt: The text prompt to generate an image from
        
    Returns:
        str: Base64 encoded image data with data URL prefix
    """
    try:
        logger.info(f"Generating image for prompt: {prompt}")
        
        # Get the model
        pipeline = get_image_generation_model()
        if pipeline is None:
            logger.warning("No model available, using fallback")
            return generate_local_image(prompt)
        
        # Generate the image
        with torch.no_grad():
            # Generate the image
            result = pipeline(
                prompt=prompt,
                num_inference_steps=20,  # Reduced for faster generation
                guidance_scale=7.5,
                width=512,
                height=512,
            )
            image = result.images[0]  # Get the first generated image
        
        # Convert to base64
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        return f"data:image/png;base64,{img_str}"
        
    except Exception as e:
        logger.error(f"Error in generate_image_from_text: {e}", exc_info=True)
        # Fallback to error image
        return generate_error_image(f"Image generation failed: {str(e)}")

# Local image generation for fallback
def generate_local_image(prompt: str) -> str:
    """
    Generate a visually appealing local image with the prompt text.
    Creates a modern, gradient background with styled text.
    """
    try:
        logger.info("Generating fallback image")
        start_time = time.time()
        
        from PIL import Image, ImageDraw, ImageFont, ImageFilter
        import random
        import math
        
        # Image dimensions
        width, height = 512, 512
        
        # Create a new image with gradient background
        def create_gradient(width, height, colors):
            base = Image.new('RGB', (width, height), (255, 255, 255))
            top = random.choice(colors)
            bottom = random.choice(colors)
            
            for y in range(height):
                # Create a gradient from top to bottom
                r = int(top[0] * (1 - y/height) + bottom[0] * (y/height))
                g = int(top[1] * (1 - y/height) + bottom[1] * (y/height))
                b = int(top[2] * (1 - y/height) + bottom[2] * (y/height))
                
                # Draw a horizontal line
                for x in range(width):
                    base.putpixel((x, y), (r, g, b))
            
            # Add some noise for texture
            for _ in range(1000):
                x, y = random.randint(0, width-1), random.randint(0, height-1)
                r, g, b = base.getpixel((x, y))
                noise = random.randint(-20, 20)
                base.putpixel((x, y), (
                    max(0, min(255, r + noise)),
                    max(0, min(255, g + noise)),
                    max(0, min(255, b + noise))
                ))
            
            # Apply a slight blur for smoothness
            return base.filter(ImageFilter.GaussianBlur(1))
        
        # Modern color palettes
        palettes = [
            [(0, 119, 182), (0, 150, 199), (0, 180, 216), (72, 202, 228), (144, 224, 239)],  # Blues
            [(255, 89, 94), (255, 202, 58), (138, 201, 38), (25, 130, 196), (106, 76, 147)],  # Vibrant
            [(254, 202, 27), (255, 89, 94), (15, 10, 222), (0, 0, 0), (255, 255, 255)],  # High contrast
            [(112, 50, 126), (164, 93, 161), (215, 137, 179), (254, 194, 186), (250, 237, 205)]  # Pastel
        ]
        
        # Create the base image with gradient
        colors = random.choice(palettes)
        image = create_gradient(width, height, colors)
        draw = ImageDraw.Draw(image)
        
        # Try to load a nice font, fallback to default
        try:
            # Try different font paths
            font_paths = [
                "C:/Windows/Fonts/Arial.ttf",
                "C:/Windows/Fonts/Calibri.ttf",
                "C:/Windows/Fonts/Times.ttf"
            ]
            font_size = 32
            font = None
            
            for path in font_paths:
                try:
                    font = ImageFont.truetype(path, font_size)
                    break
                except:
                    continue
                    
            if font is None:
                font = ImageFont.load_default()
                
        except:
            font = ImageFont.load_default()
        
        # Prepare text with word wrapping
        def wrap_text(text, font, max_width):
            lines = []
            words = text.split()
            current_line = []
            
            for word in words:
                test_line = current_line + [word]
                test_text = ' '.join(test_line)
                text_width = draw.textlength(test_text, font=font)
                
                if text_width <= max_width:
                    current_line = test_line
                else:
                    if current_line:  # Only add if there's something to add
                        lines.append(' '.join(current_line))
                    current_line = [word]
            
            if current_line:  # Add the last line
                lines.append(' '.join(current_line))
                
            return lines
        
        # Wrap the text
        max_text_width = width - 80  # 40px padding on each side
        lines = wrap_text(prompt, font, max_text_width)
        
        # Calculate total text height
        line_heights = [draw.textbbox((0, 0), line, font=font)[3] for line in lines]
        total_height = sum(line_heights) + (len(lines) - 1) * 10  # 10px between lines
        
        # Draw a semi-transparent background for the text
        padding = 20
        text_bg_height = total_height + 2 * padding
        text_bg_y = (height - text_bg_height) // 2
        
        # Create a semi-transparent overlay
        overlay = Image.new('RGBA', (width, height), (0, 0, 0, 0))
        overlay_draw = ImageDraw.Draw(overlay)
        
        # Draw rounded rectangle for text background
        bg_left = 40
        bg_top = text_bg_y
        bg_right = width - 40
        bg_bottom = text_bg_y + text_bg_height
        radius = 20
        
        # Draw the rectangle with rounded corners
        overlay_draw.rounded_rectangle(
            [bg_left, bg_top, bg_right, bg_bottom],
            radius=radius,
            fill=(0, 0, 0, 128)  # Semi-transparent black
        )
        
        # Composite the overlay onto the image
        image = Image.alpha_composite(image.convert('RGBA'), overlay).convert('RGB')
        draw = ImageDraw.Draw(image)
        
        # Draw the text
        y_position = text_bg_y + padding
        text_color = (255, 255, 255)  # White text
        
        for i, line in enumerate(lines):
            text_bbox = draw.textbbox((0, 0), line, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            x_position = (width - text_width) // 2
            
            # Add text shadow for better readability
            for offset in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
                draw.text((x_position + offset[0], y_position + offset[1]), 
                         line, font=font, fill=(0, 0, 0, 150))
            
            # Draw the main text
            draw.text((x_position, y_position), line, font=font, fill=text_color)
            y_position += line_heights[i] + 10
        
        # Convert to base64
        buffered = io.BytesIO()
        image.save(buffered, format="PNG", optimize=True, quality=85)
        img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        logger.info(f"Fallback image generated successfully in {time.time() - start_time:.2f} seconds")
        return f"data:image/png;base64,{img_str}"
    except Exception as e:
        logger.error(f"Error generating fallback image: {e}")
        try:
            img = Image.new('RGB', (100, 100), color=(255, 0, 0))
            buffered = io.BytesIO()
            img.save(buffered, format="PNG")
            return base64.b64encode(buffered.getvalue()).decode('utf-8')
        except:
            return ""

def generate_error_image(error_message: str) -> str:
    """Generate an error image with the given error message.
    
    Args:
        error_message: The error message to display on the image
        
    Returns:
        Base64 encoded PNG image
    """
    try:
        # Create a new image with a red background
        width, height = 400, 200
        img = Image.new('RGB', (width, height), color=(255, 200, 200))  # Light red background
        d = ImageDraw.Draw(img)
        
        # Add error text
        try:
            # Try to load a font
            font = ImageFont.load_default()
            # If default font is too small, scale it up
            font = ImageFont.truetype("arial.ttf", 14)  # Try to use Arial if available
        except:
            font = ImageFont.load_default()
        
        # Split the error message into multiple lines if needed
        max_width = width - 40
        lines = []
        words = error_message.split()
        current_line = []
        
        for word in words:
            test_line = ' '.join(current_line + [word])
            if d.textlength(test_line, font=font) <= max_width:
                current_line.append(word)
            else:
                if current_line:
                    lines.append(' '.join(current_line))
                current_line = [word]
        if current_line:
            lines.append(' '.join(current_line))
        
        # Draw the error message
        y_text = 20
        for line in lines:
            d.text((20, y_text), line, fill=(200, 0, 0), font=font)  # Dark red text
            y_text += 20
        
        # Add a border
        d.rectangle([(5, 5), (width-5, height-5)], outline=(200, 0, 0), width=2)
        
        # Save to bytes
        buffered = io.BytesIO()
        img.save(buffered, format="PNG")
        return base64.b64encode(buffered.getvalue()).decode('utf-8')
    except Exception as e:
        # If everything fails, return a simple red image
        try:
            img = Image.new('RGB', (100, 100), color=(255, 0, 0))
            buffered = io.BytesIO()
            img.save(buffered, format="PNG")
            return base64.b64encode(buffered.getvalue()).decode('utf-8')
        except:
            return ""

def generate_local_image(prompt: str) -> str:
    """Generate a simple image with the given prompt text as a fallback.
    
    Args:
        prompt: The text prompt to include in the image
        
    Returns:
        Base64 encoded PNG image with data URL prefix
    """
    try:
        logger.info("Generating local fallback image")
        logger.debug(f"Prompt: {prompt}")
        start_time = time.time()
        
        # Create a simple image with a gradient background
        width, height = 512, 512
        
        # Generate a color based on the prompt for consistency
        random.seed(hash(prompt) % (2**32))
        r = random.randint(180, 240)
        g = random.randint(180, 240)
        b = random.randint(180, 240)
        
        # Create a new image with the base color
        image = Image.new('RGB', (width, height), (r, g, b))
        draw = ImageDraw.Draw(image)
        
        # Add some noise for texture
        for _ in range(1000):
            x = random.randint(0, width - 1)
            y = random.randint(0, height - 1)
            noise = random.randint(-20, 20)
            r_px = max(0, min(255, r + noise))
            g_px = max(0, min(255, g + noise))
            b_px = max(0, min(255, b + noise))
            draw.point((x, y), fill=(r_px, g_px, b_px))
        
        # Add the prompt text
        try:
            # Try to load a nice font, fall back to default if not available
            try:
                font = ImageFont.truetype("arial.ttf", 24)
            except (IOError, OSError):
                font = ImageFont.load_default()
            
            # Wrap text to fit in the image
            max_width = width - 40
            words = prompt.split()
            lines = []
            current_line = []
            
            for word in words:
                test_line = ' '.join(current_line + [word])
                if draw.textlength(test_line, font=font) <= max_width:
                    current_line.append(word)
                else:
                    if current_line:
                        lines.append(' '.join(current_line))
                    current_line = [word]
            if current_line:
                lines.append(' '.join(current_line))
            
            # Calculate text block height
            text_block_height = len(lines) * 30 + 20
            y_start = (height - text_block_height) // 2
            
            # Draw semi-transparent background for text
            padding = 10
            text_bbox = (
                20 - padding,
                y_start - padding,
                width - 20 + padding,
                y_start + text_block_height + padding
            )
            
            # Create a new RGBA image for the text background
            text_bg = Image.new('RGBA', (width, height), (0, 0, 0, 0))
            bg_draw = ImageDraw.Draw(text_bg)
            
            # Draw semi-transparent rectangle
            bg_draw.rectangle(text_bbox, fill=(0, 0, 0, 180), outline=(255, 255, 255, 200))
            
            # Convert the main image to RGBA if it's not already
            if image.mode != 'RGBA':
                image = image.convert('RGBA')
                
            # Composite the text background onto the image
            image = Image.alpha_composite(image, text_bg)
            draw = ImageDraw.Draw(image)
            
            # Add text with shadow
            y_text = y_start
            for line in lines:
                # Shadow
                draw.text((21, y_text + 1), line, font=font, fill=(0, 0, 0, 180))
                # Main text
                draw.text((20, y_text), line, font=font, fill=(255, 255, 255))
                y_text += 30
            
            # Add a watermark
            try:
                watermark = "AI Generated Preview"
                wm_font = font.font_variant(size=12) if hasattr(font, 'font_variant') else font
                
                # Get text size
                if hasattr(draw, 'textlength'):  # Pillow >= 9.2.0
                    wm_width = int(draw.textlength(watermark, font=wm_font))
                    wm_height = 16  # Approximate height for 12pt font
                else:
                    # Fallback for older Pillow versions
                    wm_width, wm_height = draw.textsize(watermark, font=wm_font)
                
                # Create watermark background
                wm_padding = 8
                wm_bg = Image.new('RGBA', (wm_width + wm_padding * 2, wm_height + 6), (0, 0, 0, 128))
                wm_draw = ImageDraw.Draw(wm_bg)
                
                # Draw watermark text (centered in the background)
                text_x = (wm_bg.width - wm_width) // 2
                text_y = (wm_bg.height - wm_height) // 2
                wm_draw.text((text_x, text_y), watermark, font=wm_font, fill=(255, 255, 255, 220))
                
                # Position the watermark
                position = (width - wm_bg.width - 10, height - wm_bg.height - 10)
                
                # Create a new image for the watermark with the same size as the main image
                wm_full = Image.new('RGBA', image.size, (0, 0, 0, 0))
                wm_full.paste(wm_bg, position, wm_bg)
                
                # Composite the watermark onto the main image
                image = Image.alpha_composite(image, wm_full)
                
            except Exception as wm_error:
                logger.warning(f"Could not add watermark: {wm_error}")
                # If watermark fails, continue without it
            
            # Add a subtle border
            border_color = (r//2, g//2, b//2)
            border_width = 3
            
            # Draw border
            border = Image.new('RGBA', image.size, (0, 0, 0, 0))
            border_draw = ImageDraw.Draw(border)
            for i in range(border_width):
                border_draw.rectangle(
                    [(i, i), (width-1-i, height-1-i)],
                    outline=border_color + (200,),  # Add alpha channel
                    width=1
                )
            image = Image.alpha_composite(image, border)
            
        except Exception as text_error:
            logger.warning(f"Could not add text to fallback image: {text_error}")
        
        # Convert to RGB for final output
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Convert to base64
        buffered = io.BytesIO()
        image.save(buffered, format="PNG", optimize=True, quality=85)
        img_bytes = buffered.getvalue()
        img_str = base64.b64encode(img_bytes).decode('utf-8')
    
        # Calculate and log generation time
        generation_time = time.time() - start_time
        logger.info(f"Local fallback image generated in {generation_time:.2f} seconds")
        return f"data:image/png;base64,{img_str}"
        
    except Exception as e:
        logger.error(f"Error in generate_local_image: {e}", exc_info=True)
        # Last resort: return a simple colored image
        try:
            image = Image.new('RGB', (100, 100), color=(255, 0, 0))
            buffered = io.BytesIO()
            image.save(buffered, format="PNG")
            return f"data:image/png;base64,{base64.b64encode(buffered.getvalue()).decode('utf-8')}"
            
        except Exception as final_error:
            logger.error(f"Final fallback image generation failed: {final_error}")
            return ""

# Chat endpoints
@router.post("/chats", response_model=dict)
async def create_text_image_chat(
    chat_data: TextImageChatCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    new_chat = TextImageChat(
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

@router.get("/chats", response_model=List[dict])
async def get_text_image_chats(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    chats = db.query(TextImageChat).filter(TextImageChat.user_id == current_user.id).all()
    return [
        {
            "id": str(chat.id),
            "title": chat.title,
            "created_at": chat.created_at
        }
        for chat in chats
    ]

@router.get("/chats/{chat_id}", response_model=dict)
async def get_text_image_chat(
    chat_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    chat = db.query(TextImageChat).filter(
        TextImageChat.id == chat_id,
        TextImageChat.user_id == current_user.id
    ).first()
    
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    
    return {
        "id": str(chat.id),
        "title": chat.title,
        "created_at": chat.created_at,
        "updated_at": chat.updated_at
    }

@router.delete("/chats/{chat_id}")
async def delete_text_image_chat(
    chat_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    chat = db.query(TextImageChat).filter(
        TextImageChat.id == chat_id,
        TextImageChat.user_id == current_user.id
    ).first()
    
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    
    db.delete(chat)
    db.commit()
    
    return {"message": "Chat deleted successfully"}

# Message endpoints
@router.post("/chats/{chat_id}/messages", response_model=dict)
async def add_text_image_message(
    chat_id: str,
    request: dict,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Add a new message to a text-to-image chat and generate an image.
    Uses a fallback mechanism if the main generation fails.
    """
    # First, verify the chat exists and belongs to the user
    chat = db.query(TextImageChat).filter(
        TextImageChat.id == chat_id,
        TextImageChat.user_id == current_user.id
    ).first()
    
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    
    prompt = request.get("prompt")
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt is required")
    
    # Initialize variables
    image_data = None
    error_message = None
    
    # Try to generate image with timeout
    try:
        logger.info(f"Generating image for prompt: {prompt}")
        
        # First try with the main model
        try:
            image_data = await generate_image_from_text(prompt)
            if not image_data:
                raise ValueError("No image data returned from generator")
                
        except Exception as model_error:
            logger.warning(f"Main model failed: {str(model_error)}")
            # Fallback to local image generation
            logger.info("Falling back to local image generation")
            image_data = generate_local_image(prompt)
    
    except Exception as e:
        error_message = str(e)
        logger.error(f"Image generation failed: {error_message}")
        # Generate an error image
        image_data = generate_error_image(f"Generation failed: {error_message}")
    
    # If we still don't have image data, use a generic error
    if not image_data:
        error_message = "Failed to generate image. Please try again."
        image_data = generate_error_image(error_message)
    
    # Process the image data
    try:
        # Handle different image data formats
        if isinstance(image_data, str):
            if image_data.startswith('data:image'):
                # Extract base64 from data URL
                parts = image_data.split(',', 1)
                if len(parts) == 2:
                    image_data = parts[1]
            
            # Decode base64 to bytes
            image_bytes = base64.b64decode(image_data)
        else:
            # Assume it's already bytes
            image_bytes = image_data
        
        # Ensure uploads directory exists
        os.makedirs("uploads", exist_ok=True)
        image_filename = f"text_image_{chat_id}_{int(datetime.now().timestamp())}.png"
        image_path = os.path.join("uploads", image_filename)
        
        # Save the image
        with open(image_path, "wb") as f:
            f.write(image_bytes)
        
        # Create and save the message
        new_message = TextImageMessage(
            chat_id=chat_id,
            prompt=prompt,
            generated_image=image_path
        )
        
        db.add(new_message)
        db.commit()
        db.refresh(new_message)
        
        # Return the response with the image data
        return {
            "id": str(new_message.id),
            "prompt": prompt,
            "generated_image": f"data:image/png;base64,{base64.b64encode(image_bytes).decode('utf-8')}",
            "created_at": new_message.created_at,
            "is_fallback": error_message is not None,
            "warning": error_message
        }
        
    except Exception as e:
        logger.error(f"Error processing image data: {str(e)}")
        # Return a generic error response
        return {
            "id": f"temp_{int(datetime.now().timestamp())}",
            "prompt": prompt,
            "generated_image": generate_error_image("Error processing image"),
            "created_at": datetime.utcnow().isoformat(),
            "is_fallback": True,
            "warning": "An error occurred while processing the image"
        }

@router.get("/chats/{chat_id}/messages", response_model=List[dict])
async def get_text_image_messages(
    chat_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    chat = db.query(TextImageChat).filter(
        TextImageChat.id == chat_id,
        TextImageChat.user_id == current_user.id
    ).first()
    
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    
    messages = db.query(TextImageMessage).filter(TextImageMessage.chat_id == chat_id).all()
    
    result = []
    for message in messages:
        try:
            with open(message.generated_image, "rb") as f:
                image_bytes = f.read()
                base64_image = base64.b64encode(image_bytes).decode('utf-8')
            
            result.append({
                "id": str(message.id),
                "prompt": message.prompt,
                "generated_image": f"data:image/png;base64,{base64_image}",
                "created_at": message.created_at
            })
        except Exception as e:
            print(f"Error reading message file: {e}")
    
    return result

# Chat management endpoints
@router.post("/chats", response_model=dict)
async def create_text_image_chat(
    chat_data: TextImageChatCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    new_chat = TextImageChat(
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

@router.get("/chats", response_model=List[dict])
async def get_text_image_chats(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    chats = db.query(TextImageChat).filter(TextImageChat.user_id == current_user.id).all()
    
    result = []
    for chat in chats:
        result.append({
            "id": str(chat.id),
            "title": chat.title,
            "created_at": chat.created_at
        })
    
    return result

@router.delete("/chats/{chat_id}", response_model=dict)
async def delete_text_image_chat(
    chat_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    chat = db.query(TextImageChat).filter(
        TextImageChat.id == chat_id,
        TextImageChat.user_id == current_user.id
    ).first()
    
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    
    messages = db.query(TextImageMessage).filter(TextImageMessage.chat_id == chat_id).all()
    for message in messages:
        try:
            if os.path.exists(message.generated_image):
                os.remove(message.generated_image)
        except Exception as e:
            print(f"Error deleting image file: {e}")
        
        db.delete(message)
    
    db.delete(chat)
    db.commit()
    
    return {"message": "Chat deleted successfully"}

# Direct generation endpoint (without saving to chat)
@router.post("/text-to-image/generate")
async def generate_image_from_text_direct(
    request: dict,
    current_user: User = Depends(get_current_user)
):
    """
    Generate an image from text without saving to chat history
    
    Request body should contain:
    - prompt: The text prompt for image generation
    - width: (optional) Width of the generated image (default: 384)
    - height: (optional) Height of the generated image (default: 384)
    - num_inference_steps: (optional) Number of denoising steps (default: 20)
    """
    try:
        prompt = request.get("prompt", "")
        if not prompt:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Prompt is required"
            )
            
        logger.info(f"Received image generation request for prompt: {prompt[:50]}...")
        
        # Generate the image (returns base64 string)
        logger.info("Starting image generation...")
        image_data = await generate_image_from_text(prompt)
        
        if not image_data:
            logger.error("Failed to generate image: Empty response from generator")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to generate image: Empty response from generator"
            )
            
        logger.info(f"Image generated successfully. Data length: {len(image_data) if image_data else 0} chars")
        logger.debug(f"First 100 chars of image data: {image_data[:100] if image_data else ''}")
        
        # Ensure the image data has the data URL prefix
        if not image_data.startswith('data:image'):
            image_data = f"data:image/png;base64,{image_data}"
        
        # Return the image data in a consistent format
        return {
            "status": "success",
            "data": {
                "image": image_data,
                "prompt": prompt,
                "is_fallback": not bool(get_image_generation_model())
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in generate_image_from_text_direct: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate image: {str(e)}"
        )
