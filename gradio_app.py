"""
IdentiPic - Gradio Web Application

A beautiful web interface for family photo identification using deep learning.

Features:
- Upload photos (single or group)
- Detect and identify all faces
- Visual output with bounding boxes
- Confidence scores
- Camera support

Usage:
    python gradio_app.py
"""

import gradio as gr
from PIL import Image
import numpy as np
from pathlib import Path

from inference import FaceIdentifier


# Initialize the face identifier
print("🚀 Initializing IdentiPic...")
identifier = FaceIdentifier()
print("✅ Ready!\n")


def identify_people(image, min_detection_conf=0.9, unknown_threshold=0.85, show_confidence=True):
    """
    Process an uploaded image and identify all people.
    
    Args:
        image: numpy array or PIL Image
        min_detection_conf: Minimum confidence for face detection (0-1)
        unknown_threshold: Minimum confidence to classify as known person (0-1)
        show_confidence: Whether to show confidence scores
        
    Returns:
        tuple: (annotated_image, results_text)
    """
    if image is None:
        return None, "❌ Please upload an image first!"
    
    # Convert to PIL Image if numpy array
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    
    # Identify faces
    results = identifier.identify_faces(
        image, 
        min_confidence=min_detection_conf,
        unknown_threshold=unknown_threshold
    )
    
    # Handle no faces found
    if len(results) == 0:
        results_text = "❌ No faces detected in the image.\n\n"
        results_text += "💡 Tips:\n"
        results_text += "• Make sure faces are clearly visible\n"
        results_text += "• Ensure good lighting\n"
        results_text += "• Try lowering the detection confidence threshold\n"
        return image, results_text
    
    # Draw bounding boxes
    annotated_image = identifier.draw_results(image, results, show_confidence=show_confidence)
    
    # Create results text with colors (faces are already sorted left-to-right)
    results_text = f"✅ Found {len(results)} face(s) in the photo (ordered left to right):\n\n"
    
    for i, result in enumerate(results, 1):
        name = result['class_name']
        conf = result['classification_confidence'] * 100
        det_conf = result['detection_confidence'] * 100
        color_name = result['color_name']
        
        # Get additional decision factors
        raw_score = result.get('raw_score', 'N/A')
        quality_pass = result.get('is_quality_pass', 'N/A')
        
        # Add color emoji for visual reference
        color_emoji = {
            'Red': '🔴',
            'Teal': '🔵',
            'Yellow': '🟡',
            'Gray': '⚫',
            'Green': '🟢'
        }.get(color_name, '⚪')
        
        results_text += f"{color_emoji} **Face {i} ({color_name} box): {name}**\n"
        results_text += f"   📊 **Decision Factors:**\n"
        results_text += f"   • Softmax confidence: {conf:.1f}% (threshold: 80%)\n"
        results_text += f"   • Raw score (feature quality): {raw_score:.3f} (threshold: 2.3)\n"
        results_text += f"   • Feature quality pass: {quality_pass}\n"
        results_text += f"   • Detection confidence: {det_conf:.1f}%\n"
        
        # Decision explanation
        if name == "Unknown":
            if conf < 80:
                results_text += f"   🎯 **Decision:** Unknown (softmax confidence {conf:.1f}% < 80%)\n"
            elif not quality_pass:
                results_text += f"   🎯 **Decision:** Unknown (raw score {raw_score:.3f} < 2.3)\n"
            else:
                results_text += f"   🎯 **Decision:** Unknown (both checks failed)\n"
        else:
            results_text += f"   🎯 **Decision:** {name} (both checks passed)\n"
        
        results_text += "\n"
    
    # Add interpretation
    results_text += "\n📊 How to Read Results:\n"
    results_text += "• **Face ordering**: Left to right in your image\n"
    results_text += "• **Box colors**: Match the colored squares around faces\n"
    results_text += "• **Confidence > 80%**: Known family member ✅\n"
    results_text += "• **Confidence < 80%**: Labeled as 'Unknown' ⚠️\n"
    results_text += "\n💡 Tip: If Unknown people show family names, increase 'Unknown Person Threshold' to 0.85-0.90\n"
    
    return annotated_image, results_text


def create_interface():
    """Create and configure the Gradio interface."""
    
    # Custom CSS for better styling
    custom_css = """
    .gradio-container {
        font-family: 'Arial', sans-serif;
    }
    .title {
        text-align: center;
        color: #2c3e50;
    }
    .description {
        text-align: center;
        color: #7f8c8d;
        font-size: 18px;
    }
    """
    
    # Create interface
    with gr.Blocks(css=custom_css, title="IdentiPic - Family Photo Identification") as app:
        
        # Header
        gr.Markdown(
            """
            # 📸 IdentiPic - Family Photo Identification
            
            Upload a photo to identify family members using AI! Works with both single person and group photos.
            
            **Trained to recognize:** BalajiS, RaghavB, SudhaJ
            """,
            elem_classes="title"
        )
        
        # Main content
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📤 Upload Photo")
                
                # Image input
                input_image = gr.Image(
                    label="Upload a photo",
                    type="pil",
                    sources=["upload", "webcam"],
                    height=400
                )
                
                # Settings
                with gr.Accordion("⚙️ Advanced Settings", open=False):
                    detection_confidence = gr.Slider(
                        minimum=0.5,
                        maximum=0.99,
                        value=0.9,
                        step=0.05,
                        label="Face Detection Confidence Threshold",
                        info="Lower values detect more faces but may include false positives"
                    )
                    
                    unknown_threshold = gr.Slider(
                        minimum=0.50,
                        maximum=0.95,
                        value=0.85,
                        step=0.05,
                        label="Unknown Person Threshold",
                        info="If classification confidence < threshold, label as 'Unknown'. Higher = stricter (Recommended: 0.85-0.90 for group photos)"
                    )
                    
                    show_conf = gr.Checkbox(
                        value=True,
                        label="Show confidence scores on image",
                        info="Display confidence percentages on bounding boxes"
                    )
                
                # Action button
                identify_btn = gr.Button(
                    "🔍 Identify People",
                    variant="primary",
                    size="lg"
                )
            
            with gr.Column(scale=1):
                gr.Markdown("### 📊 Results")
                
                # Output image
                output_image = gr.Image(
                    label="Identified faces",
                    type="pil",
                    height=400
                )
                
                # Results text
                results_text = gr.Markdown(
                    label="Details",
                    value="Upload an image and click 'Identify People' to get started!"
                )
        
        # Examples section
        gr.Markdown("### 💡 How to use:")
        gr.Markdown(
            """
            1. **Upload a photo** using the image box above (or use webcam)
            2. **Adjust settings** if needed (optional)
            3. **Click "Identify People"** to run identification
            4. **View results** with bounding boxes and confidence scores
            
            **Tips:**
            - Works best with clear, well-lit photos
            - Can identify multiple people in group photos
            - Green/teal/yellow boxes indicate different identified people
            - Confidence scores help assess accuracy
            """
        )
        
        # Example images (if available)
        example_dir = Path('data/splits/test')
        if example_dir.exists():
            example_images = []
            for person_dir in example_dir.iterdir():
                if person_dir.is_dir():
                    images = list(person_dir.glob('*.jpg'))
                    if images:
                        example_images.append([str(images[0])])
                    if len(example_images) >= 3:
                        break
            
            if example_images:
                gr.Examples(
                    examples=example_images,
                    inputs=input_image,
                    label="📷 Try these example photos"
                )
        
        # About section
        with gr.Accordion("ℹ️ About IdentiPic", open=False):
            gr.Markdown(
                """
                **IdentiPic** is a family photo identification system powered by deep learning.
                
                **Technology Stack:**
                - **Model**: MobileNetV2 (pretrained on ImageNet)
                - **Face Detection**: MTCNN (Multi-task Cascaded Convolutional Networks)
                - **Framework**: PyTorch + Gradio
                - **Accuracy**: 100% on test set
                
                **How it works:**
                1. MTCNN detects all faces in the uploaded photo
                2. Each face is cropped and preprocessed
                3. MobileNetV2 classifies each face (with confidence thresholding for "Unknown")
                4. Results are displayed with bounding boxes and names
                
                **Model Training:**
                - Dataset: 450 augmented images (135 clean originals, 150 per person)
                - Training: 20 epochs (~6 minutes)
                - Best validation accuracy: 98.48%
                - Test accuracy: 100% (69/69 correct)
                
                Built with ❤️ using systematic ML methodology
                """
            )
        
        # Connect button to function
        identify_btn.click(
            fn=identify_people,
            inputs=[input_image, detection_confidence, unknown_threshold, show_conf],
            outputs=[output_image, results_text]
        )
    
    return app


def main():
    """Launch the Gradio application."""
    print("=" * 70)
    print("🚀 Launching IdentiPic Web Application")
    print("=" * 70)
    print()
    
    # Create interface
    app = create_interface()
    
    # Launch
    print("🌐 Starting server...")
    print()
    print("📱 The web interface will open in your browser automatically")
    print("💻 If not, open: http://127.0.0.1:7860")
    print()
    print("⏹️  Press Ctrl+C to stop the server")
    print("=" * 70)
    print()
    
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,  # Set to True to create public link
        show_error=True,
        quiet=False
    )


if __name__ == '__main__':
    main()

