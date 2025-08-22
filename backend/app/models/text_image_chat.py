from sqlalchemy import Column, String, DateTime, Text, ForeignKey
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
import uuid
from app.utils.db import Base

class TextImageChat(Base):
    __tablename__ = "text_image_chats"
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = Column(String, ForeignKey("users.id"), nullable=False)
    title = Column(String, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Relationships
    user = relationship("User", back_populates="text_image_chats")
    messages = relationship("TextImageMessage", back_populates="chat", cascade="all, delete-orphan")

class TextImageMessage(Base):
    __tablename__ = "text_image_messages"
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    chat_id = Column(String, ForeignKey("text_image_chats.id"), nullable=False)
    prompt = Column(Text, nullable=False)  # Text prompt
    generated_image = Column(String, nullable=False)  # Path to generated image
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationships
    chat = relationship("TextImageChat", back_populates="messages")
