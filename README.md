

https://github.com/user-attachments/assets/4c8e9169-6f6c-49ba-a2b7-6d5164633d92

# 📚 Shazam for Books

> Point your webcam at a book cover. It detects, scans, and identifies — automatically.

A fully local desktop app that uses **YOLOv8 object detection + EasyOCR** to identify books in real time. No barcode. No ISBN. No button press. Just hold a book up to your webcam and watch it work.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?style=flat-square)
![YOLOv8](https://img.shields.io/badge/YOLOv8-object%20detection-purple?style=flat-square)
![EasyOCR](https://img.shields.io/badge/EasyOCR-local%20inference-orange?style=flat-square)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)

---

## ✨ How it works

| Step | What happens |
|------|-------------|
| 1 | Opens your laptop webcam via OpenCV |
| 2 | **YOLOv8n** runs on every frame, looking specifically for a `book` object |
| 3 | The moment a book is confidently detected, the frame is cropped to just the cover |
| 4 | **EasyOCR** reads the text from that cropped region (runs fully locally — no cloud) |
| 5 | The cleaned text hits the free **Google Books API** |
| 6 | Title, Author, and Description appear in the side panel instantly |
| 7 | The last result stays visible until the next book is scanned |

---

## 🖥️ UI Layout

```
┌──────────────────────────────┬───────────────────────────┐
│                              │  Shazam for Books         │
│   [live webcam feed]         │  ● Book identified        │
│                              │  ───────────────────────  │
│   ┌─ · · · · · · · · ─┐     │  TITLE                    │
│   ·  The Pragmatic    ·      │  The Pragmatic            │
│   ·  Programmer       · ◄──  │  Programmer               │
│   ·  [word boxes]     ·  OCR │                           │
│   └─ · · · · · · · · ─┘     │  AUTHOR                   │
│                              │  David Thomas,            │
│  [Q] Quit  ← auto-scans →   │  Andrew Hunt              │
└──────────────────────────────│                           │
                               │  DESCRIPTION              │
                               │  Straight talk and        │
                               │  practical advice on      │
                               │  software craft...        │
                               └───────────────────────────┘
```

**Camera feed shows:**
- 🟢 Green bounding box — book detected, about to scan
- 🟡 Amber box + word-level OCR boxes — scan complete
- Pulsing `SCANNING...` overlay — OCR + API running
- Countdown bar at top — auto-resets after result
- `[Q] Quit` bar at bottom

**Right panel shows:**
- Status dot only (`Book detected` / `Scanning...` / `Book identified` / `Not found`)
- Title, Author, Description — stays until next scan overwrites it

---

## 🚀 Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/yourusername/shazam-for-books.git
cd shazam-for-books
```

### 2. Create a virtual environment

```bash
python -m venv bookscanner-env

# Mac / Linux
source bookscanner-env/bin/activate

# Windows
bookscanner-env\Scripts\activate
```

### 3. Install dependencies

```bash
pip install opencv-python easyocr requests numpy python-dotenv ultralytics
```

> **First run notes:**
> - `ultralytics` auto-downloads `yolov8n.pt` (~6 MB) on first launch
> - EasyOCR downloads its model (~100 MB) the first time a scan fires
> - Both are cached locally after the first run

### 4. Set up your environment variables

```bash
cp .env.example .env
```

Edit `.env`:

```env
GOOGLE_API_KEY=your_google_books_api_key_here
GOOGLE_BOOKS_URL=https://www.googleapis.com/books/v1/volumes
```

> **Get a free API key:** [console.cloud.google.com](https://console.cloud.google.com/) → Enable **Books API** → Credentials → Create API Key.
> The app also works without a key using Google's public quota, but you may get rate-limited.

### 5. Run it

```bash
python book_scanner.py
```

---

## ⌨️ Controls

| Key | Action |
|-----|--------|
| `Q` | Quit |

That's it. Everything else is fully automatic.

---

## 🏗️ Architecture

```
Webcam (OpenCV)
      │
      ▼  every frame
YOLOv8n — is there a book? (COCO class 73)
      │
      ├── No book → idle, keep scanning
      │
      └── Book detected (conf ≥ 45%)
            │
            ▼
      Crop frame to book bounding box
            │
            ▼  background thread
      EasyOCR (CRAFT + CRNN, fully local)
      Reads text from cropped cover → confidence-filtered strings
            │
            ▼
      Build search query (top 3 strings by length)
            │
            ▼
      Google Books REST API
      Returns: Title, Author(s), Description
            │
            ▼
      OpenCV UI Renderer
      Frozen frame + OCR word boxes + side panel update
            │
            ▼  after 3 seconds
      Auto-reset → live feed resumes, panel keeps last result
```

**Key design decisions:**
- **YOLOv8 replaces contour detection** — understands what a book actually looks like vs any rectangle
- **OCR on cropped region only** — faster and more accurate than running on the full frame
- **Background thread** — UI never blocks during OCR or API calls
- **Panel info persists** — last result stays visible until a new book is successfully identified
- **Secrets in `.env`** via `python-dotenv` — never hardcoded

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `opencv-python` | Webcam capture, UI rendering, all drawing primitives |
| `ultralytics` | YOLOv8n — real book object detection |
| `easyocr` | On-device OCR, no cloud required |
| `requests` | Google Books API calls |
| `numpy` | Frame manipulation |
| `python-dotenv` | Secure environment variable loading |

---

## 🔧 Tuning

Two constants at the top of `book_scanner.py` you can adjust:

```python
YOLO_CONF_THRESHOLD  = 0.45   # raise to 0.55 if getting false positives
AUTO_RESET_SECONDS   = 3.0    # how long result stays frozen before live feed resumes
```

---

## 🔮 Potential Enhancements

Contributions welcome! Here are some ideas:

- [ ] **ISBN barcode fallback** — if OCR confidence is low, try reading the barcode
- [ ] **Shelf mode** — detect and scan multiple book spines in a single wide shot
- [ ] **Save to reading list** — export scanned books to CSV / Notion / Goodreads
- [ ] **GPU support** — enable EasyOCR + YOLO GPU mode for faster inference
- [ ] **Fuzzy query matching** — use RapidFuzz to clean OCR noise before querying
- [ ] **Open Library fallback** — secondary API if Google Books returns no result
- [ ] **Cover image in panel** — fetch and render the book thumbnail from the API
- [ ] **GUI wrapper** — Tkinter or PyQt window instead of raw OpenCV canvas

---

## 🤝 Contributing

This project is open source and contributions are welcome!

1. Fork the repo
2. Create your feature branch: `git checkout -b feature/shelf-mode`
3. Commit your changes: `git commit -m 'Add shelf scanning mode'`
4. Push to the branch: `git push origin feature/shelf-mode`
5. Open a Pull Request

Please keep PRs focused and include a short description of what you changed and why.

---

## 📁 Project Structure

```
shazam-for-books/
├── book_scanner.py     # Main application
├── .env                # Your secrets (git-ignored)
├── .env.example        # Template — safe to commit
├── .gitignore
└── README.md
```

## 🙏 Acknowledgements

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [EasyOCR](https://github.com/JaidedAI/EasyOCR) — Jaided AI
- [Google Books API](https://developers.google.com/books)
- [OpenCV](https://opencv.org/)
