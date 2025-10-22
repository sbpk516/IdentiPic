"""
IdentiPic - Family Photo Identification System
Main application file with Gradio interface

This is a hello-world version to verify setup.
Will be expanded in later phases.
"""

import gradio as gr
from PIL import Image


def identify_person(image):
    """
    Identify person in uploaded photo.
    
    Args:
        image: PIL Image uploaded by user
        
    Returns:
        str: Identification result with confidence
    """
    # TODO: Phase 3-4 - Add face detection and model inference
    # For now, just return a test message
    
    if image is None:
        return "No image uploaded. Please upload a photo."
    
    # Get image dimensions for verification
    width, height = image.size
    
    return f"""
    ✅ Image uploaded successfully!
    
    📊 Image Info:
    - Size: {width}x{height} pixels
    - Format: {image.format if hasattr(image, 'format') else 'PIL Image'}
    
    🚧 Model not yet loaded (Phase 4)
    
    Next steps:
    - Phase 3: Collect and process training data
    - Phase 4: Train MobileNetV2 model
    - Phase 5: Integrate face detection (MTCNN) and model inference
    
    This is a hello-world test. Setup is working! 🎉
    """


# Create Gradio Interface
interface = gr.Interface(
    fn=identify_person,
    inputs=gr.Image(type="pil", label="Upload Family Photo"),
    outputs=gr.Textbox(label="Identification Result", lines=10),
    title="IdentiPic - Family Photo Identification",
    description="""
    Upload a photo to identify family members (BalajiS, SudhaJ, or RaghavB).
    
    🚧 **Currently in Setup Phase** - This is a test version to verify installation.
    
    **Status**: Phase 2 Complete ✅  
    **Next**: Phase 3 - Data Collection & Processing
    """,
    examples=None,  # Will add example images in Phase 3
    theme=gr.themes.Soft(),
)


if __name__ == "__main__":
    print("=" * 60)
    print("🚀 Starting IdentiPic Application")
    print("=" * 60)
    print("\n📍 Phase 2: Project Setup")
    print("✅ Testing Gradio interface...\n")
    
    # Launch with specific settings
    interface.launch(
        server_name="127.0.0.1",  # localhost only
        server_port=7860,
        share=False,  # Don't create public link
        show_error=True,
        quiet=False,
    )


