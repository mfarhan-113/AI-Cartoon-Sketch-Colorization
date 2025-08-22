from sqlalchemy import Column, String, DateTime, ForeignKey
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
import uuid
from app.utils.db import Base

class SketchChat(Base):
    __tablename__ = "sketch_chats"
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = Column(String, ForeignKey("users.id"), nullable=False)
    title = Column(String, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Relationships
    user = relationship("User", back_populates="sketch_chats")
    messages = relationship("SketchMessage", back_populates="chat", cascade="all, delete-orphan")

class SketchMessage(Base):
    __tablename__ = "sketch_messages"
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    chat_id = Column(String, ForeignKey("sketch_chats.id"), nullable=False)
    input_image = Column(String, nullable=False)  # Path to input sketch image
    output_image = Column(String, nullable=True)  # Path to colorized output image (now nullable for minimal backend)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationships
    chat = relationship("SketchChat", back_populates="messages")
