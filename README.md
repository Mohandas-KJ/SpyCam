# SpyCam

### See. Detect. Record. Stay in Control.

**SpyCam** is a Python-based Linux webcam monitoring system designed to combine continuous video recording, AI-powered person detection, and authenticated remote video streaming in one modular application.

Built around OpenCV, YOLO, FastAPI, and SQLite, SpyCam aims to provide a flexible foundation for transparent, locally controlled webcam monitoring.

> **Project status:** Active development — Alpha (`0.1.0`). Core components are being developed and tested individually. Full application integration and end-to-end validation are still pending.

---

## Features

| Feature | Description |
|---|---|
| Camera Management | Initialize and manage webcam devices using OpenCV |
| Shared Frame Pipeline | Distribute camera frames to multiple consumers |
| Continuous Recording | Record video into configurable MP4 segments |
| AI Person Detection | Identify people in frames using YOLO |
| Detection Events | Store detection timestamps and confidence scores |
| SQLite Storage | Maintain recording and detection metadata |
| Retention Management | Remove expired recordings based on configured retention |
| Authenticated Streaming | Protect live MJPEG streaming with bearer-token authentication |
| CLI Interface | Provide a command-line entry point for SpyCam |

### Designed for modularity

SpyCam separates camera acquisition, recording, detection, storage, and streaming into independent modules. This makes the system easier to understand, extend, test, and maintain.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application |
| OpenCV | Camera access and video processing |
| Ultralytics YOLO | Person detection |
| FastAPI | Streaming API |
| Uvicorn | ASGI server |
| SQLite | Metadata storage |
| Pydantic | Configuration validation |
| PyYAML | YAML configuration |
| Typer | Command-line interface |

---

## Architecture

SpyCam is organized into independent functional modules.

```text
SpyCam/
│
├── spycam/
│   ├── cli/             # Command-line interface
│   ├── camera/          # Camera and shared frame pipeline
│   ├── config/          # Application configuration
│   ├── detection/       # YOLO person detection and events
│   ├── recording/       # Continuous segmented recording
│   ├── storage/         # SQLite and storage management
│   ├── streaming/       # Authentication and video streaming
│   ├── utils/           # Logging utilities
│   │
│   ├── main.py
│   └── __init__.py
│
├── tests/               # Automated tests and practical exercises
├── config.yaml          # Application configuration
├── requirements.txt
├── pyproject.toml
├── README.md
├── LICENSE
└── .gitignore
```

### Camera pipeline

The intended application architecture uses a single camera owner and a shared frame distribution layer.

```text
             Webcam
                |
                v
         Camera Manager
                |
                v
            FrameHub
                |
       +--------+--------+
       |        |        |
       v        v        v
   Recorder  Detector  Streaming
       |        |        |
       v        v        v
     MP4     SQLite   MJPEG API
```

Recording and detection are independent consumers of the shared camera frames. Person detection is intended to annotate activity while continuous recording continues independently.

---

## Installation

### Requirements

- Linux operating system
- Python 3.10 or newer
- Webcam supported by OpenCV
- FFmpeg (for future media-processing workflows)
- Internet connection for installing Python dependencies

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/SpyCam.git
cd SpyCam
```

Replace `YOUR_USERNAME` with your GitHub username.

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

For development and testing:

```bash
python -m pip install -e ".[dev]"
```

### 4. Configure SpyCam

Review `config.yaml` and adjust the camera, recording, detection, storage, and streaming settings.

### 5. Verify installation

```bash
spycam --help
```

---

## Configuration

SpyCam uses a centralized `config.yaml` file.

Example:

```yaml
camera:
  device: 0
  resolution: "1920x1080"
  fps: 30

detection:
  enabled: true
  model: "yolov8n.pt"
  confidence: 0.65
  sample_fps: 5

recording:
  enabled: true
  continuous: true
  segment_seconds: 900
  post_detection_seconds: 180

storage:
  directory: "~/SpyCam"
  retention_days: 30
  minimum_free_space_gb: 2.0

streaming:
  enabled: true
  host: "127.0.0.1"
  port: 8080
  authentication: true
  access_networks:
    - lan
    - vpn
```

Configuration values are validated using Pydantic.

---

## Security

Security is a core design consideration in SpyCam.

Current security-related design choices include:

- Bearer-token authentication for streaming endpoints.
- Access tokens supplied through environment variables.
- Constant-time token comparison.
- Localhost as the default streaming bind address.
- Explicit opt-in required for remote server binding.
- No automatic router port forwarding.

### Configure the streaming token

Generate a secure token:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Set it in your shell:

```bash
export SPYCAM_ACCESS_TOKEN="YOUR_GENERATED_TOKEN"
```

Do not commit access tokens or credentials to the repository.

**Important:** Bearer authentication does not encrypt network traffic. Remote deployments must use HTTPS/TLS and appropriate firewall restrictions, or a properly secured VPN tunnel. Remote streaming should not be exposed directly to the public internet.

---

## Current Development Status

SpyCam is under active development.

| Component | Development status |
|---|---|
| Configuration and validation | Implemented |
| Logging | Implemented |
| Camera manager | Implemented |
| Shared frame distribution | Implemented |
| SQLite database | Implemented |
| Storage management | Implemented |
| Recording segments | Implemented |
| Video recorder | Implemented |
| YOLO person detector | Implemented |
| Detection event manager | Implemented |
| Streaming authentication | Implemented |
| MJPEG streaming routes | Implemented |
| FastAPI server | Implemented |
| Full application orchestration | Pending |
| Automated integration tests | Pending |
| Complete CLI workflows | Pending |
| End-to-end remote streaming validation | Pending |

*Implemented means the individual component has been written; it does not imply that the complete application has passed end-to-end testing.*

---

## Roadmap

- [x] Establish modular Python project structure
- [x] Implement camera and frame management
- [x] Implement SQLite storage
- [x] Implement segmented video recording
- [x] Implement YOLO person detection
- [x] Implement detection event management
- [x] Implement streaming authentication
- [x] Implement FastAPI streaming components
- [ ] Complete application orchestration
- [ ] Integrate camera, recording, and detection pipelines
- [ ] Complete streaming security and deployment validation
- [ ] Implement complete CLI workflows
- [ ] Build comprehensive automated test suite
- [ ] Add webcam discovery and device selection
- [ ] Perform end-to-end system testing

---

## Contributing

Contributions, suggestions, and bug reports are welcome.

Before contributing:

1. Read the project structure and understand the relevant module.
2. Keep components modular and independently testable.
3. Add tests for new functionality.
4. Never introduce hardcoded credentials or unauthenticated public streaming.
5. Document significant architectural changes.

---

## License

SpyCam is distributed under the MIT License. See [LICENSE](LICENSE) for details.

---

<p align="center">
  **SpyCam — See. Detect. Record. Stay in Control.**
</p>