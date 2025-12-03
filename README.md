# Invoice Scanner AI

A lightweight local invoice scanner powered by **Qwen2-VL-2B**, a vision-language AI model. Extracts key information from invoices in seconds — no cloud APIs, no subscriptions, 100% local.

## Features

- **Multi-page PDF support** — Scans all pages and combines results
- **Multiple formats** — JPG, PNG, PDF, BMP, WEBP, GIF, TIFF
- **Fully local** — No data leaves your machine
- **Lightweight** — Runs on CPU (GPU optional for speed)

## Extracted Fields

- Invoice Number
- Date
- Total Amount
- Vendor Name
- Line Items (when visible)

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/invoice-scanner-ai.git
cd invoice-scanner-ai
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. First run (downloads ~4GB model)

```bash
python scan_invoice.py
```

## Usage

1. Drop your invoice file into the folder
2. Rename it to one of: `facture`, `invoice`, or `factura` (with any supported extension)
3. Run the script:

```bash
python scan_invoice.py
```

### Example

```
📎 Found: facture.pdf
📄 Converting PDF (4 pages)...
   ✓ Page 1/4
   ✓ Page 2/4
   ✓ Page 3/4
   ✓ Page 4/4
🚀 Loading AI Model...
👀 Scanning 4 page(s)...

==================== RESULTS ====================
{
  "Invoice Number": "INV-2024-001234",
  "Date": "2024-12-01",
  "Total Amount": "€1,250.00",
  "Vendor Name": "ACME Corp",
  "Line Items": [...]
}
==================================================
```

## Requirements

- Python 3.10+
- ~8GB RAM (for CPU inference)
- ~4GB disk space (for model weights)
- GPU optional (NVIDIA recommended for faster inference)

## Model

This project uses [Qwen2-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct), a 2 billion parameter vision-language model by Alibaba. It's one of the best lightweight alternatives for local document understanding.

## License

MIT License — use freely for personal and commercial projects.

