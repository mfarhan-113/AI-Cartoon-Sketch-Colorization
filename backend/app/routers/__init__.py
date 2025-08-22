from fastapi import APIRouter
from . import sketch_colorization, text_to_image

# Create main router
router = APIRouter()

# Include all routers
router.include_router(sketch_colorization.router, prefix="/sketch", tags=["sketch"])
router.include_router(text_to_image.router, prefix="/text-to-image", tags=["text-to-image"])

# This makes the router available when importing the package
__all__ = ["router", "sketch_colorization", "text_to_image"]
