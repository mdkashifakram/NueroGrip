# NeuroGrip 🦾

**Affordable EMG-based prosthetic hand control system for India**

![Status](https://img.shields.io/badge/Status-In%20Development-yellow)
![License](https://img.shields.io/badge/License-MIT-green)
![Cost](https://img.shields.io/badge/Target%20Cost-Under%20₹15,000-blue)

---

## 🎯 Mission

India has 20+ million people with limb disabilities, yet advanced prosthetics cost ₹5-15 lakhs. **NeuroGrip** aims to change that by building an open-source, affordable myoelectric prosthetic hand control system for **under ₹15,000**.

## ✨ Features

- **EMG-based gesture recognition** — Control prosthetic hand using muscle signals
- **5 gestures supported** — Rest, Fist, Open, Pinch, Point
- **85-95% accuracy** — Machine learning powered classification
- **<100ms latency** — Real-time response
- **Edge deployment** — Runs on ESP32/Raspberry Pi
- **Open source** — Fully documented, community driven

## 🛠️ Hardware Cost Breakdown

| Component | Cost (₹) |
|-----------|----------|
| MyoWare 2.0 EMG Sensor (x2) | 5,000-6,000 |
| ESP32 DevKit | 500-700 |
| Ag/AgCl Electrodes (100 pack) | 500-800 |
| Servo Motors SG90 (x5) | 500-750 |
| 3D Printed Hand | 2,000-3,000 |
| Wires, connectors, misc | 500 |
| **Total** | **₹9,000-12,000** |

## 📁 Project Structure

```
neurogrip/
├── arduino/                 # Microcontroller firmware
│   ├── emg_reader/          # EMG signal acquisition
│   └── servo_controller/    # Prosthetic hand servo control
├── python/                  # Python ML pipeline
│   ├── data_collection/     # Dataset collection tools
│   ├── processing/          # Signal processing
│   ├── training/            # Model training
│   ├── inference/           # Real-time classification
│   └── tests/               # Unit tests
├── models/                  # Trained ML models
├── data/                    # Datasets
├── docs/                    # Documentation
│   └── COMPLETE_GUIDE.md    # Full step-by-step guide
└── hardware/                # Schematics & 3D models
```

## 🚀 Quick Start

```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/neurogrip.git
cd neurogrip

# Setup Python environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows
pip install -r requirements.txt

# Visualize EMG signal
python python/data_collection/visualize_signal.py --port /dev/ttyUSB0

# Collect training data
python python/data_collection/collect_data.py --port /dev/ttyUSB0

# Train model
python python/training/train_model.py --dataset data/datasets/your_dataset.json

# Run real-time classification
python python/inference/realtime_classifier.py --port /dev/ttyUSB0
```

## 📖 Documentation

**[→ Complete Step-by-Step Guide](docs/COMPLETE_GUIDE.md)** — 2000+ lines covering everything from EMG basics to deployment

## 📊 Supported Gestures

| Gesture | Muscles | Prosthetic Action |
|---------|---------|-------------------|
| 🖐️ Rest | Relaxed | Default position |
| ✊ Fist | Flexors | Power grip |
| 🖐️ Open | Extensors | Release objects |
| 🤏 Pinch | Thumb + Index | Pick small items |
| 👆 Point | Index extended | Press buttons |

## 🏗️ System Architecture

```
┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│ Forearm  │───►│   EMG    │───►│   ML     │───►│Prosthetic│
│ Muscles  │    │ Sensors  │    │ Model    │    │  Hand    │
└──────────┘    └──────────┘    └──────────┘    └──────────┘
                     │               │
                 MyoWare 2.0    TensorFlow Lite
                 ESP32 ADC      ~30KB model
```

## 🤝 Contributing

We welcome contributions! See [CONTRIBUTING.md](docs/CONTRIBUTING.md) for guidelines.

**Areas needing help:**
- [ ] Multi-channel EMG (4-8 sensors)
- [ ] Mobile app (Flutter/React Native)
- [ ] Improved 3D hand designs
- [ ] Hindi/regional language docs
- [ ] Clinical testing protocols

## 🇮🇳 Indian Organizations to Connect With

| Organization | Focus |
|--------------|-------|
| [BMVSS (Jaipur Foot)](https://jaipurfoot.org) | Prosthetic limb fitment |
| [Mobility India](https://mobility-india.org) | Rehabilitation services |
| [ALIMCO](https://alimco.in) | Government manufacturing |
| [IIT Madras TTK Center](https://www.iitm.ac.in) | Research |

## 📜 License

MIT License — See [LICENSE](LICENSE)

## 🙏 Acknowledgments

- [OpenBionics](https://openbionics.org) — Open prosthetic designs
- [MyoWare](https://myoware.com) — EMG sensor platform
- [InMoov](https://inmoov.fr) — 3D printed hand designs

---

<p align="center">
  <b>Made with ❤️ for accessibility in India</b><br>
  <i>Because everyone deserves a helping hand</i>
</p>
