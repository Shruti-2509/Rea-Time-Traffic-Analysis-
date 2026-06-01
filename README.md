# Real-Time Traffic Analysis and Smart Signal Management

A professional scaffold for a Python-based dashboard that manages traffic signals at a four-way intersection using RT-DETR, OpenCV, PyTorch/Ultralytics, Streamlit, Plotly, and SQLite.

## Overview

The system is designed to manage traffic flows on four roads:
- North Road
- East Road
- South Road
- West Road

The current prototype uses:
- North Road: local laptop webcam
- East Road: traffic video file
- South Road: traffic video file
- West Road: traffic video file

Future enhancements will support live camera stream URLs for East, South, and West.

## Features

- Capture frames from four independent inputs
- Detect vehicles with RT-DETR
- Count vehicles per road and classify density
- Track waiting time for each direction
- Smart signal decision logic with minimum green duration
- Emergency vehicle priority handling
- Modern dark Streamlit dashboard with Plotly analytics
- SQLite logging for traffic history and emergency events

## Tech stack

- Python 3.10+
- RT-DETR / Ultralytics
- OpenCV
- PyTorch and Torchvision
- Streamlit
- Plotly
- NumPy and Pandas
- SQLite

## Project structure

- `streamlit_app.py` - Streamlit dashboard entrypoint
- `pyproject.toml` - package definition and dependencies
- `requirements.txt` - runtime dependencies
- `src/` - application modules
- `data/videos/` - traffic video sources
- `resources/models/` - RT-DETR model assets
- `docs/` - architecture and design documentation
- `tests/` - automated unit tests

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the dashboard

```bash
streamlit run streamlit_app.py
```

## Development

- Add RT-DETR inference logic in `src/detector.py`
- Build live feed handling in `src/camera_input.py`
- Extend signal logic in `src/signal_controller.py`
- Grow dashboard UI in `src/dashboard.py`
- Log traffic and emergencies in `src/database.py`

## Notes

This scaffold is intentionally built for later expansion to live stream URLs, emergency priority detection, and full signal timing automation.
