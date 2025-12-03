import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image
import os
import fitz  # PyMuPDF - no Poppler needed!


SUPPORTED_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp', '.webp', '.gif', '.tiff', '.pdf']


def find_invoice_file():
    """Search for invoice file with supported extensions."""
    base_names = ['facture', 'invoice', 'factura']
    
    for base in base_names:
        for ext in SUPPORTED_EXTENSIONS:
            filename = f"{base}{ext}"
            if os.path.exists(filename):
                return filename
    return None


def convert_pdf_to_images(pdf_path):
    """Convert ALL pages of PDF to PIL Images using PyMuPDF."""
    images = []
    
    try:
        pdf_document = fitz.open(pdf_path)
        total_pages = len(pdf_document)
        
        print(f"📄 Converting PDF ({total_pages} pages)...")
        
        for page_num in range(total_pages):
            page = pdf_document[page_num]
            # Render at 200 DPI for good quality
            matrix = fitz.Matrix(200/72, 200/72)
            pix = page.get_pixmap(matrix=matrix)
            
            # Convert to PIL Image
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            images.append(img)
            print(f"   ✓ Page {page_num + 1}/{total_pages}")
        
        pdf_document.close()
        return images
        
    except Exception as e:
        print(f"❌ Error converting PDF: {e}")
        return None


def load_images(file_path):
    """Load image(s) from file. Returns list of PIL Images."""
    ext = os.path.splitext(file_path)[1].lower()
    
    if ext == '.pdf':
        return convert_pdf_to_images(file_path)
    else:
        return [Image.open(file_path)]


def scan_invoice():
    # Check for invoice file
    file_path = find_invoice_file()
    
    if not file_path:
        print("⚠️ WAITING: Please add your invoice to this folder.")
        print(f"   Supported names: facture, invoice, factura")
        print(f"   Supported formats: {', '.join(SUPPORTED_EXTENSIONS)}")
        return

    print(f"📎 Found: {file_path}")
    
    # Load image(s) - handles multi-page PDFs
    images = load_images(file_path)
    if images is None or len(images) == 0:
        return
    
    print(f"🚀 Loading AI Model (this downloads ~2GB the first time)...")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2-VL-2B-Instruct",
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True
    )
    
    processor = AutoProcessor.from_pretrained(
        "Qwen/Qwen2-VL-2B-Instruct", 
        min_pixels=256*28*28, 
        max_pixels=1280*28*28
    )

    # Build message with ALL images
    content = []
    for i, img in enumerate(images):
        content.append({"type": "image", "image": img})
    
    content.append({
        "type": "text", 
        "text": f"This invoice has {len(images)} page(s). Extract these details from ALL pages combined into a single JSON: Invoice Number, Date, Total Amount, Vendor Name, and list of Line Items if visible."
    })

    messages = [{"role": "user", "content": content}]

    # Prepare inputs
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    # Generate
    print(f"👀 Scanning {len(images)} page(s)...")
    generated_ids = model.generate(**inputs, max_new_tokens=1024)
    output_text = processor.batch_decode(
        generated_ids, 
        skip_special_tokens=True, 
        clean_up_tokenization_spaces=False
    )
    
    print("\n" + "="*20 + " RESULTS " + "="*20)
    print(output_text[0])
    print("="*50)


if __name__ == "__main__":
    scan_invoice()
