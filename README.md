# Cartoon-Identifier

A small Flask web application that analyzes uploaded cartoon images (JPG, PNG, or WEBP up to 12 MB) using Pillow and Gemini AI (`gemini-3.5-flash-lite`) to identify characters, shows/movies, visual clues, confidence level, and alternative suggestions.

## Features
- Drag-and-drop or click-to-browse image upload with live preview
- In-memory Pillow validation, orientation fix, resize (max 1024 px), JPEG conversion, and metadata/GPS removal (images are never stored permanently)
- Structured 12-field JSON output via Pydantic and `google-genai`
- Clear error handling for unsupported/corrupted files, oversized uploads, rate limits (429), offline errors, and unrecognized characters

## Setup (Windows CMD)
1. Create a `.env` file in the project root with your Gemini API key:
   ```text
   GEMINI_API_KEY=your_api_key_here
   ```
2. Create and activate a virtual environment (Python 3.11+ recommended):
   ```cmd
   python -m venv .venv
   .venv\Scripts\activate
   ```
3. Install dependencies:
   ```cmd
   pip install -r requirements.txt
   ```
4. Run the app:
   ```cmd
   python app.py
   ```
   Open `http://127.0.0.1:5000` in your browser.
