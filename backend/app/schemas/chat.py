from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime

# Sketch Chat Schemas
class SketchChatBase(BaseModel):
    title: str

class SketchChatCreate(SketchChatBase):
    pass

class SketchChatUpdate(BaseModel):
    title: Optional[str] = None

class SketchMessageBase(BaseModel):
    input_image: str
    output_image: Optional[str] = None

class SketchMessageCreate(SketchMessageBase):
    pass

class SketchMessageResponse(SketchMessageBase):
    id: str
    chat_id: str
    created_at: datetime
    
    class Config:
        orm_mode = True

class SketchChatResponse(SketchChatBase):
    id: str
    user_id: str
    created_at: datetime
    updated_at: Optional[datetime] = None
    messages: List[SketchMessageResponse] = []
    
    class Config:
        orm_mode = True

# Text-to-Image Chat Schemas
class TextImageChatBase(BaseModel):
    title: str

class TextImageChatCreate(TextImageChatBase):
    pass

class TextImageChatUpdate(BaseModel):
    title: Optional[str] = None

class TextImageMessageBase(BaseModel):
    prompt: str
    generated_image: Optional[str] = None

class TextImageMessageCreate(TextImageMessageBase):
    chat_id: str

class TextImageMessageResponse(TextImageMessageBase):
    id: str
    chat_id: str
    created_at: datetime
    
    class Config:
        orm_mode = True

class TextImageChatResponse(TextImageChatBase):
    id: str
    user_id: str
    created_at: datetime
    updated_at: Optional[datetime] = None
    messages: List[TextImageMessageResponse] = []
    
    class Config:
        orm_mode = True
