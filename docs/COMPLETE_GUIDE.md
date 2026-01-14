# EMG-Based Gesture Recognition for Prosthetic Hand Control

## A Complete Guide for Building Affordable Myoelectric Control Systems in India

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Understanding EMG Signals](#2-understanding-emg-signals)
3. [Hardware Requirements](#3-hardware-requirements)
4. [Development Environment Setup](#4-development-environment-setup)
5. [Hardware Assembly & Electrode Placement](#5-hardware-assembly--electrode-placement)
6. [Signal Acquisition](#6-signal-acquisition)
7. [Signal Processing Pipeline](#7-signal-processing-pipeline)
8. [Dataset Collection](#8-dataset-collection)
9. [Machine Learning Model](#9-machine-learning-model)
10. [Real-Time Inference System](#10-real-time-inference-system)
11. [Prosthetic Hand Integration](#11-prosthetic-hand-integration)
12. [Testing & Validation](#12-testing--validation)
13. [Troubleshooting Guide](#13-troubleshooting-guide)
14. [Future Enhancements](#14-future-enhancements)
15. [Resources & References](#15-resources--references)

---

## 1. Introduction

### 1.1 The Problem

India has an estimated 20+ million people living with limb disabilities. While prosthetic limbs are available, most are either:

- **Passive/cosmetic** — No functional movement
- **Body-powered** — Require harnesses and cables, uncomfortable
- **Myoelectric (advanced)** — Cost ₹5-15 lakhs, unaffordable for most

The gap between need and access is enormous. A farmer who loses a hand cannot afford a ₹10 lakh bionic arm, yet deserves functional restoration.

### 1.2 The Solution

This guide walks you through building an **affordable myoelectric control system** using:

- Low-cost EMG sensors (~₹3,000)
- Open-source machine learning
- Edge computing (Raspberry Pi/ESP32)
- 3D-printed prosthetic hands

**Target cost: Under ₹15,000** for a functional gesture-controlled prosthetic hand.

### 1.3 What You'll Build

By the end of this guide, you'll have:

1. A working EMG signal acquisition system
2. A trained ML model that recognizes 5+ hand gestures
3. Real-time gesture classification running on edge hardware
4. Integration with servo-controlled prosthetic fingers

### 1.4 Prerequisites

- Basic Python programming
- Familiarity with Arduino/electronics (helpful but not required)
- Soldering skills (basic)
- Access to a computer with USB ports

### 1.5 Time Estimate

| Phase | Duration |
|-------|----------|
| Hardware procurement | 1-2 weeks |
| Setup & signal acquisition | 1 week |
| Signal processing | 1 week |
| Dataset collection | 1 week |
| Model training | 1 week |
| Real-time system | 1 week |
| Integration & testing | 2 weeks |
| **Total** | **8-10 weeks** |

---

## 2. Understanding EMG Signals

### 2.1 What is EMG?

**Electromyography (EMG)** measures the electrical activity produced by skeletal muscles. When your brain decides to move a muscle:

1. Motor neurons in the spinal cord fire action potentials
2. These signals travel down nerve fibers to muscle tissue
3. Muscle fibers contract, generating electrical potentials (0.1-5 mV)
4. Surface electrodes can detect this activity through the skin

### 2.2 Why EMG for Prosthetics?

**Key insight:** Even after amputation, the residual limb retains muscles that *would have* controlled the missing hand. When an amputee *thinks* about closing their fist, the forearm muscles still fire — we just need to detect and interpret those signals.

```
INTACT HAND                          AFTER AMPUTATION
                                     
Brain: "Close fist"                  Brain: "Close fist"
    ↓                                    ↓
Motor neurons fire                   Motor neurons fire
    ↓                                    ↓
Forearm muscles contract             Residual muscles contract
    ↓                                    ↓
Hand closes                          EMG sensors detect signal
                                         ↓
                                     ML model interprets intent
                                         ↓
                                     Prosthetic hand closes
```

### 2.3 EMG Signal Characteristics

| Property | Value | Notes |
|----------|-------|-------|
| Amplitude | 0.1 - 5 mV | Very small, needs amplification |
| Frequency range | 20 - 500 Hz | Most energy between 50-150 Hz |
| Noise sources | Power line (50Hz), motion artifacts, electrode noise | Must be filtered |
| Electrode type | Ag/AgCl surface electrodes | Non-invasive |

### 2.4 Surface EMG vs. Intramuscular EMG

| Type | Method | Pros | Cons |
|------|--------|------|------|
| **Surface EMG (sEMG)** | Electrodes on skin | Non-invasive, easy to use | Lower signal quality, crosstalk |
| **Intramuscular EMG** | Needle electrodes in muscle | High signal quality | Invasive, requires medical supervision |

**We use surface EMG** — it's practical, safe, and sufficient for gesture recognition.

### 2.5 Relevant Forearm Muscles

For hand gesture control, we target these muscle groups:

```
FOREARM ANATOMY (Right arm, palm up)

ANTERIOR (Underside) - FLEXORS
┌─────────────────────────────────────┐
│                                     │
│  Flexor Carpi Radialis    ← Wrist flexion
│  Flexor Carpi Ulnaris     ← Wrist flexion  
│  Flexor Digitorum         ← Finger flexion (grip)
│  Flexor Pollicis Longus   ← Thumb flexion
│                                     │
└─────────────────────────────────────┘

POSTERIOR (Topside) - EXTENSORS
┌─────────────────────────────────────┐
│                                     │
│  Extensor Carpi Radialis  ← Wrist extension
│  Extensor Digitorum       ← Finger extension (open)
│  Extensor Pollicis        ← Thumb extension
│  Extensor Carpi Ulnaris   ← Wrist extension
│                                     │
└─────────────────────────────────────┘
```

**Different gestures activate different combinations:**

| Gesture | Primary Muscles | EMG Pattern |
|---------|-----------------|-------------|
| Rest | None | Low amplitude baseline |
| Fist | Flexor digitorum, flexor carpi | High flexor activity |
| Open hand | Extensor digitorum | High extensor activity |
| Pinch | Flexor pollicis, flexor digitorum (partial) | Moderate, localized |
| Point | Extensor indicis, flexor digitorum (partial) | Mixed pattern |
| Wrist flex | Flexor carpi radialis/ulnaris | Proximal flexor activity |

---

## 3. Hardware Requirements

### 3.1 Bill of Materials (Budget Setup)

| Component | Specification | Quantity | Approx. Cost (₹) | Source |
|-----------|---------------|----------|------------------|--------|
| MyoWare 2.0 Muscle Sensor | Single-channel EMG | 1-2 | 2,500-3,000 each | Robu.in, RoboKits |
| ESP32 DevKit | Dual-core, WiFi, BLE | 1 | 500-700 | Amazon.in, Robu.in |
| Arduino Nano | ATmega328P | 1 | 300-400 | Amazon.in |
| Ag/AgCl Electrodes | Disposable, pre-gelled | 100 pack | 500-800 | Amazon.in (medical supplies) |
| Electrode Gel | Conductive gel | 1 tube | 150-250 | Pharmacy, Amazon |
| Jumper Wires | Male-Male, Male-Female | 1 set | 150 | Any electronics store |
| Breadboard | 830 points | 1 | 100-150 | Any electronics store |
| USB Cables | Micro-USB / USB-C | 2 | 200 | Any store |
| 9V Battery + Connector | Power supply | 1 | 100 | Electronics store |
| **Total (Budget)** | | | **₹5,000-8,000** | |

### 3.2 Bill of Materials (Better Setup)

| Component | Specification | Quantity | Approx. Cost (₹) | Source |
|-----------|---------------|----------|------------------|--------|
| MyoWare 2.0 Muscle Sensor | Single-channel EMG | 4 | 10,000-12,000 | Robu.in |
| Raspberry Pi 4 | 4GB RAM | 1 | 4,000-5,000 | Robu.in, ThinkRobotics |
| ESP32 DevKit | For sensor interface | 1 | 500-700 | Amazon.in |
| MCP3008 ADC | 8-channel, 10-bit | 1 | 200-300 | Robu.in |
| Ag/AgCl Electrodes | Disposable | 200 pack | 1,000 | Amazon.in |
| Electrode Gel | Conductive | 2 tubes | 400 | Pharmacy |
| Servo Motors | SG90 or MG90S | 5 | 500-750 | Robu.in |
| 3D Printed Hand | InMoov or Ada Hand | 1 | 2,000-3,000 | Local 3D printing |
| Power Supply | 5V 3A | 1 | 300 | Amazon.in |
| Wires, connectors, misc | | | 500 | |
| **Total (Better)** | | | **₹20,000-25,000** | |

### 3.3 Vendor Directory (India)

| Vendor | Website | Best For |
|--------|---------|----------|
| Robu.in | robu.in | Arduino, sensors, motors |
| RoboKits India | robokits.co.in | MyoWare, specialized sensors |
| ThinkRobotics | thinkrobotics.in | Raspberry Pi, dev boards |
| Amazon India | amazon.in | Electrodes, general electronics |
| Cytron | my.cytron.io | Motor drivers, robotics |
| AliExpress | aliexpress.com | Bulk orders, cheaper (longer shipping) |

### 3.4 MyoWare 2.0 Sensor Details

The MyoWare 2.0 is an all-in-one EMG sensor that handles:

- Signal amplification (gain adjustable)
- Rectification and smoothing
- Analog output (0-3.3V or 0-5V)

**Pinout:**

```
MyoWare 2.0 Board
┌─────────────────────────┐
│  (+) ─── Positive electrode (muscle belly)
│  (-) ─── Negative electrode (muscle belly, 2cm away)
│  (R) ─── Reference electrode (bony area)
│                         │
│  VIN ─── 3.3V or 5V power
│  GND ─── Ground
│  SIG ─── Analog output signal
│  RAW ─── Raw (unrectified) signal
└─────────────────────────┘
```

**Output modes:**

| Mode | Signal | Use Case |
|------|--------|----------|
| ENV (default) | Rectified + smoothed envelope | Gesture detection |
| RAW | Full EMG waveform | Research, advanced analysis |

---

## 4. Development Environment Setup

### 4.1 Operating System

This guide works on:
- Windows 10/11
- macOS
- Linux (Ubuntu 20.04+, Raspberry Pi OS)

### 4.2 Python Environment

```bash
# Create virtual environment
python -m venv emg_prosthetic_env

# Activate (Linux/Mac)
source emg_prosthetic_env/bin/activate

# Activate (Windows)
emg_prosthetic_env\Scripts\activate

# Install dependencies
pip install numpy scipy matplotlib scikit-learn tensorflow pyserial joblib pandas
```

### 4.3 Required Python Packages

Create a `requirements.txt`:

```
numpy>=1.21.0
scipy>=1.7.0
matplotlib>=3.4.0
scikit-learn>=1.0.0
tensorflow>=2.8.0
pyserial>=3.5
joblib>=1.1.0
pandas>=1.3.0
seaborn>=0.11.0
```

Install with:
```bash
pip install -r requirements.txt
```

### 4.4 Arduino IDE Setup

1. Download Arduino IDE from [arduino.cc](https://www.arduino.cc/en/software)
2. Install ESP32 board support:
   - Go to File → Preferences
   - Add to "Additional Board Manager URLs":
     ```
     https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json
     ```
   - Go to Tools → Board → Boards Manager
   - Search "ESP32" and install

3. Install required libraries:
   - Sketch → Include Library → Manage Libraries
   - Install: "ESP32Servo"

### 4.5 Project Directory Structure

```
emg_prosthetic_project/
│
├── arduino/
│   ├── emg_reader/
│   │   └── emg_reader.ino
│   └── servo_controller/
│       └── servo_controller.ino
│
├── python/
│   ├── data_collection/
│   │   ├── collect_data.py
│   │   └── visualize_signal.py
│   │
│   ├── processing/
│   │   ├── emg_processor.py
│   │   └── feature_extraction.py
│   │
│   ├── training/
│   │   ├── train_model.py
│   │   └── evaluate_model.py
│   │
│   ├── inference/
│   │   ├── realtime_classifier.py
│   │   └── prosthetic_controller.py
│   │
│   └── utils/
│       └── helpers.py
│
├── models/
│   ├── emg_gesture_model.h5
│   ├── emg_gesture_model.tflite
│   └── emg_scaler.pkl
│
├── data/
│   └── datasets/
│
├── docs/
│   └── electrode_placement.md
│
├── requirements.txt
└── README.md
```

Create this structure:

```bash
mkdir -p emg_prosthetic_project/{arduino/{emg_reader,servo_controller},python/{data_collection,processing,training,inference,utils},models,data/datasets,docs}
cd emg_prosthetic_project
```

---

## 5. Hardware Assembly & Electrode Placement

### 5.1 Circuit Diagram (Single Channel)

```
                    ┌─────────────────┐
                    │   MyoWare 2.0   │
                    │                 │
    Forearm ───────►│ (+) (-) (R)     │
    Electrodes      │                 │
                    │ VIN  GND  SIG   │
                    └──┬────┬────┬────┘
                       │    │    │
                       │    │    │
                    ┌──┴────┴────┴────┐
                    │     ESP32       │
                    │                 │
                    │  3.3V  GND  A0  │
                    │                 │
                    │      USB        │
                    └───────┬─────────┘
                            │
                            ▼
                       Computer
                    (Serial Monitor)
```

### 5.2 Wiring Connections

| MyoWare Pin | ESP32 Pin | Wire Color (suggested) |
|-------------|-----------|------------------------|
| VIN | 3.3V | Red |
| GND | GND | Black |
| SIG | GPIO36 (A0) | Yellow |
| RAW | GPIO39 (A3) - optional | Blue |

**Important Notes:**
- Use 3.3V, NOT 5V, with ESP32 (ADC is 3.3V max)
- Keep wires short to minimize noise
- Avoid running signal wires near power lines

### 5.3 Multi-Channel Setup (4 sensors)

```
                    ┌─────────────┐
  Electrode Set 1 ──►│ MyoWare #1  │──► GPIO36 (A0)
                    └─────────────┘
                    ┌─────────────┐
  Electrode Set 2 ──►│ MyoWare #2  │──► GPIO39 (A3)
                    └─────────────┘
                    ┌─────────────┐
  Electrode Set 3 ──►│ MyoWare #3  │──► GPIO34 (A6)
                    └─────────────┘
                    ┌─────────────┐
  Electrode Set 4 ──►│ MyoWare #4  │──► GPIO35 (A7)
                    └─────────────┘
                            │
                    ┌───────┴───────┐
                    │     ESP32     │
                    │   (shared     │
                    │   VIN & GND)  │
                    └───────────────┘
```

### 5.4 Electrode Placement Guide

**Skin Preparation (Critical for Signal Quality):**

1. Clean the skin with alcohol wipe
2. If hairy, shave the electrode sites
3. Lightly abrade skin with prep pad (removes dead skin)
4. Apply small amount of electrode gel
5. Attach electrodes firmly

**Placement for Gesture Recognition:**

```
RIGHT FOREARM (palm facing up, elbow at left)

ANTERIOR VIEW (Underside - Flexors)
┌──────────────────────────────────────────────────────────┐
│                                                          │
│    ELBOW                                        WRIST    │
│      │                                            │      │
│      │   [REF]                                    │      │
│      │     ▼                                      │      │
│      │    ┌─┐  (Reference on bony elbow)          │      │
│      │    └─┘                                     │      │
│      │                                            │      │
│      │        [+]────[−]                          │      │
│      │         ▲      ▲                           │      │
│      │         │      │                           │      │
│      │    Flexor Digitorum                        │      │
│      │    (2cm apart, on muscle belly)            │      │
│      │                                            │      │
│      │    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~            │      │
│      │    Muscle belly (thickest part)            │      │
│      │                                            │      │
└──────────────────────────────────────────────────────────┘

POSTERIOR VIEW (Topside - Extensors)
┌──────────────────────────────────────────────────────────┐
│                                                          │
│    ELBOW                                        WRIST    │
│      │                                            │      │
│      │                                            │      │
│      │        [+]────[−]                          │      │
│      │         ▲      ▲                           │      │
│      │         │      │                           │      │
│      │    Extensor Digitorum                      │      │
│      │    (2cm apart)                             │      │
│      │                                            │      │
└──────────────────────────────────────────────────────────┘
```

**Finding the Right Spot:**

1. **Flexors (grip):** Place fingers on your forearm underside. Make a fist — feel for the muscle that bulges. That's where electrodes go.

2. **Extensors (open hand):** Place fingers on forearm topside. Spread fingers wide — feel for the muscle that contracts.

3. **Reference:** Place on a bony area (elbow, wrist bone) where there's minimal muscle activity.

### 5.5 Electrode Distance

| Parameter | Recommended | Why |
|-----------|-------------|-----|
| (+) to (-) distance | 2 cm | Optimal signal pickup |
| Reference distance | >5 cm from active electrodes | Clean reference |
| Electrode size | 1-2 cm diameter | Standard Ag/AgCl |

### 5.6 Common Placement Mistakes

| Mistake | Problem | Solution |
|---------|---------|----------|
| Electrodes on tendon | Weak signal | Move to muscle belly |
| Too far apart | Low amplitude | Keep at 2cm |
| Poor skin contact | Noise, dropouts | Clean skin, use gel |
| Near elbow joint | Motion artifacts | Avoid joint areas |
| Reference on muscle | Contaminated reference | Use bony prominence |

---

## 6. Signal Acquisition

### 6.1 Arduino/ESP32 Code for Reading EMG

Create file: `arduino/emg_reader/emg_reader.ino`

```cpp
/*
 * EMG Signal Reader for Prosthetic Hand Control
 * 
 * Reads analog EMG signals from MyoWare sensor(s)
 * Sends data via Serial to Python for processing
 * 
 * Hardware: ESP32 DevKit + MyoWare 2.0
 */

// Pin definitions
const int EMG_PIN_1 = 36;  // GPIO36 (ADC1_CH0) - Flexors
const int EMG_PIN_2 = 39;  // GPIO39 (ADC1_CH3) - Extensors (if using)
const int LED_PIN = 2;     // Built-in LED for status

// Sampling configuration
const int SAMPLE_RATE = 1000;           // Hz
const int SAMPLE_INTERVAL_US = 1000000 / SAMPLE_RATE;  // Microseconds
const int BAUD_RATE = 115200;

// Calibration
const float ADC_REF_VOLTAGE = 3.3;
const int ADC_RESOLUTION = 4095;  // 12-bit ADC

// Variables
unsigned long lastSampleTime = 0;
bool isCalibrating = false;
float baselineValue = 0;
int calibrationSamples = 0;
const int CALIBRATION_COUNT = 1000;

void setup() {
  // Initialize serial communication
  Serial.begin(BAUD_RATE);
  while (!Serial) {
    ; // Wait for serial port to connect
  }
  
  // Configure ADC
  analogReadResolution(12);  // 12-bit resolution (0-4095)
  analogSetAttenuation(ADC_11db);  // Full range: 0-3.3V
  
  // Configure pins
  pinMode(LED_PIN, OUTPUT);
  pinMode(EMG_PIN_1, INPUT);
  pinMode(EMG_PIN_2, INPUT);
  
  // Startup indication
  for (int i = 0; i < 3; i++) {
    digitalWrite(LED_PIN, HIGH);
    delay(100);
    digitalWrite(LED_PIN, LOW);
    delay(100);
  }
  
  Serial.println("EMG_READER_READY");
  Serial.println("Commands: CAL (calibrate), START, STOP");
}

void calibrate() {
  Serial.println("CALIBRATING...");
  Serial.println("Keep arm relaxed for 3 seconds");
  
  isCalibrating = true;
  baselineValue = 0;
  calibrationSamples = 0;
  
  delay(1000);  // Let user prepare
  
  while (calibrationSamples < CALIBRATION_COUNT) {
    int rawValue = analogRead(EMG_PIN_1);
    baselineValue += rawValue;
    calibrationSamples++;
    delayMicroseconds(1000);
  }
  
  baselineValue /= CALIBRATION_COUNT;
  isCalibrating = false;
  
  Serial.print("BASELINE:");
  Serial.println(baselineValue);
  Serial.println("CALIBRATION_COMPLETE");
}

void loop() {
  // Check for commands
  if (Serial.available() > 0) {
    String command = Serial.readStringUntil('\n');
    command.trim();
    
    if (command == "CAL") {
      calibrate();
    } else if (command == "START") {
      Serial.println("STREAMING_START");
    } else if (command == "STOP") {
      Serial.println("STREAMING_STOP");
    }
  }
  
  // Sample at fixed rate
  unsigned long currentTime = micros();
  if (currentTime - lastSampleTime >= SAMPLE_INTERVAL_US) {
    lastSampleTime = currentTime;
    
    // Read EMG channels
    int raw1 = analogRead(EMG_PIN_1);
    int raw2 = analogRead(EMG_PIN_2);
    
    // Convert to voltage
    float voltage1 = (raw1 / (float)ADC_RESOLUTION) * ADC_REF_VOLTAGE;
    float voltage2 = (raw2 / (float)ADC_RESOLUTION) * ADC_REF_VOLTAGE;
    
    // Send data (timestamp, channel1, channel2)
    Serial.print(millis());
    Serial.print(",");
    Serial.print(voltage1, 4);
    Serial.print(",");
    Serial.println(voltage2, 4);
    
    // Visual feedback - LED brightness proportional to signal
    int ledBrightness = map(raw1, 0, 4095, 0, 255);
    analogWrite(LED_PIN, ledBrightness);
  }
}
```

### 6.2 Python Serial Reader

Create file: `python/data_collection/visualize_signal.py`

```python
"""
EMG Signal Visualization
Real-time plotting of EMG signals from Arduino/ESP32

Usage:
    python visualize_signal.py --port /dev/ttyUSB0
    python visualize_signal.py --port COM3  (Windows)
"""

import serial
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from collections import deque
import argparse
import sys

class EMGVisualizer:
    def __init__(self, port, baud_rate=115200, buffer_size=2000):
        """Initialize EMG visualizer"""
        self.port = port
        self.baud_rate = baud_rate
        self.buffer_size = buffer_size
        
        # Data buffers (circular)
        self.time_buffer = deque(maxlen=buffer_size)
        self.ch1_buffer = deque(maxlen=buffer_size)
        self.ch2_buffer = deque(maxlen=buffer_size)
        
        # Serial connection
        self.ser = None
        self.is_running = False
        
        # Plotting
        self.fig = None
        self.ax1 = None
        self.ax2 = None
        self.line1 = None
        self.line2 = None
        
    def connect(self):
        """Establish serial connection"""
        try:
            self.ser = serial.Serial(self.port, self.baud_rate, timeout=1)
            print(f"Connected to {self.port}")
            
            # Wait for Arduino ready message
            while True:
                if self.ser.in_waiting:
                    line = self.ser.readline().decode().strip()
                    print(f"Arduino: {line}")
                    if "EMG_READER_READY" in line:
                        break
            
            return True
        except serial.SerialException as e:
            print(f"Error connecting to {self.port}: {e}")
            return False
    
    def calibrate(self):
        """Send calibration command"""
        self.ser.write(b"CAL\n")
        print("Calibration started...")
        
        while True:
            if self.ser.in_waiting:
                line = self.ser.readline().decode().strip()
                print(f"  {line}")
                if "CALIBRATION_COMPLETE" in line:
                    break
    
    def setup_plot(self):
        """Initialize matplotlib figure"""
        plt.style.use('dark_background')
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Channel 1 (Flexors)
        self.line1, = self.ax1.plot([], [], 'cyan', linewidth=0.8)
        self.ax1.set_xlim(0, self.buffer_size)
        self.ax1.set_ylim(0, 3.3)
        self.ax1.set_ylabel('Voltage (V)')
        self.ax1.set_title('Channel 1: Flexor Muscles (Grip)')
        self.ax1.grid(True, alpha=0.3)
        
        # Channel 2 (Extensors)
        self.line2, = self.ax2.plot([], [], 'lime', linewidth=0.8)
        self.ax2.set_xlim(0, self.buffer_size)
        self.ax2.set_ylim(0, 3.3)
        self.ax2.set_xlabel('Samples')
        self.ax2.set_ylabel('Voltage (V)')
        self.ax2.set_title('Channel 2: Extensor Muscles (Open Hand)')
        self.ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
    
    def update_plot(self, frame):
        """Animation update function"""
        # Read available data
        while self.ser.in_waiting:
            try:
                line = self.ser.readline().decode().strip()
                parts = line.split(',')
                
                if len(parts) == 3:
                    timestamp = float(parts[0])
                    ch1 = float(parts[1])
                    ch2 = float(parts[2])
                    
                    self.time_buffer.append(timestamp)
                    self.ch1_buffer.append(ch1)
                    self.ch2_buffer.append(ch2)
            except (ValueError, UnicodeDecodeError):
                pass
        
        # Update lines
        if len(self.ch1_buffer) > 0:
            x_data = range(len(self.ch1_buffer))
            self.line1.set_data(x_data, list(self.ch1_buffer))
            self.line2.set_data(x_data, list(self.ch2_buffer))
        
        return self.line1, self.line2
    
    def run(self):
        """Start visualization"""
        if not self.connect():
            return
        
        # Optional calibration
        response = input("Run calibration? (y/n): ")
        if response.lower() == 'y':
            self.calibrate()
        
        # Send start command
        self.ser.write(b"START\n")
        
        # Setup and run plot
        self.setup_plot()
        ani = FuncAnimation(
            self.fig, 
            self.update_plot, 
            interval=20,  # 50 FPS
            blit=True,
            cache_frame_data=False
        )
        
        print("\nVisualization started. Close window to exit.")
        print("Try: Rest → Fist → Open Hand → Pinch")
        
        plt.show()
        
        # Cleanup
        self.ser.write(b"STOP\n")
        self.ser.close()
        print("Connection closed.")


def main():
    parser = argparse.ArgumentParser(description='EMG Signal Visualizer')
    parser.add_argument('--port', type=str, required=True,
                        help='Serial port (e.g., /dev/ttyUSB0 or COM3)')
    parser.add_argument('--baud', type=int, default=115200,
                        help='Baud rate (default: 115200)')
    args = parser.parse_args()
    
    visualizer = EMGVisualizer(args.port, args.baud)
    visualizer.run()


if __name__ == "__main__":
    main()
```

### 6.3 Running Signal Acquisition

```bash
# 1. Upload Arduino code to ESP32
#    (Use Arduino IDE: Tools → Board → ESP32 Dev Module)
#    (Tools → Port → Select your port)
#    (Click Upload)

# 2. Run Python visualizer
cd python/data_collection
python visualize_signal.py --port /dev/ttyUSB0  # Linux
python visualize_signal.py --port COM3           # Windows
python visualize_signal.py --port /dev/cu.usbserial-XXX  # Mac
```

### 6.4 What Good Signals Look Like

```
REST (relaxed arm):
──────────────────────────────────  (flat, low amplitude ~0.2-0.5V)

FIST (strong grip):
    ╱╲   ╱╲   ╱╲                   (high amplitude, 1-2V on flexor channel)
───╱──╲─╱──╲─╱──╲───────────────

OPEN HAND (fingers spread):
    ╱╲   ╱╲   ╱╲                   (high amplitude on extensor channel)
───╱──╲─╱──╲─╱──╲───────────────

TRANSITION:
               ╱╲ ╱╲
──────────────╱──╲──╲─────────────  (brief spike then returns to new state)
```

**Red Flags (Bad Signal):**

| Problem | Visual | Cause |
|---------|--------|-------|
| 50Hz noise | Regular sine wave pattern | Power line interference |
| Flatline | No response to movement | Loose electrode, dead sensor |
| Saturated | Stuck at 3.3V | Gain too high, electrode too close to muscle |
| Excessive noise | Chaotic, no pattern | Poor skin contact, electromagnetic interference |

---

## 7. Signal Processing Pipeline

### 7.1 Processing Overview

```
Raw EMG → Bandpass Filter → Notch Filter → Rectification → Smoothing → Features
```

### 7.2 Complete Signal Processor Class

Create file: `python/processing/emg_processor.py`

```python
"""
EMG Signal Processing Module

Implements filtering, rectification, and feature extraction
for EMG-based gesture recognition.
"""

import numpy as np
from scipy import signal
from scipy.stats import skew, kurtosis
from typing import Dict, List, Tuple, Optional


class EMGProcessor:
    """
    EMG Signal Processor for Gesture Recognition
    
    Handles:
    - Bandpass filtering (20-450 Hz)
    - Notch filtering (50 Hz power line)
    - Full-wave rectification
    - Envelope detection
    - Feature extraction
    """
    
    def __init__(self, sample_rate: int = 1000):
        """
        Initialize EMG processor.
        
        Args:
            sample_rate: Sampling frequency in Hz
        """
        self.fs = sample_rate
        self.nyquist = sample_rate / 2
        
        # Design filters
        self._design_filters()
        
        # Feature names (for reference)
        self.feature_names = [
            'mav', 'rms', 'var', 'std', 'wl', 
            'zc', 'ssc', 'iemg', 'mav_slope',
            'skewness', 'kurtosis', 'peak', 'mean_freq'
        ]
    
    def _design_filters(self):
        """Design all digital filters"""
        
        # Bandpass filter: 20-450 Hz
        # EMG energy is primarily in this range
        low_cutoff = 20 / self.nyquist
        high_cutoff = min(450 / self.nyquist, 0.99)  # Must be < 1
        
        self.b_bandpass, self.a_bandpass = signal.butter(
            4,  # Filter order
            [low_cutoff, high_cutoff],
            btype='band'
        )
        
        # Notch filter: 50 Hz (India power line frequency)
        notch_freq = 50 / self.nyquist
        quality_factor = 30  # Higher = narrower notch
        
        self.b_notch, self.a_notch = signal.iirnotch(
            notch_freq * self.nyquist,  # Frequency in Hz
            quality_factor,
            self.fs
        )
        
        # Low-pass filter for envelope detection: 10 Hz
        envelope_cutoff = 10 / self.nyquist
        self.b_lowpass, self.a_lowpass = signal.butter(
            2,
            envelope_cutoff,
            btype='low'
        )
    
    def preprocess(self, raw_signal: np.ndarray) -> np.ndarray:
        """
        Apply full preprocessing pipeline to raw EMG signal.
        
        Args:
            raw_signal: Raw EMG signal array
            
        Returns:
            Processed signal (filtered and rectified)
        """
        if len(raw_signal) < 20:
            return raw_signal
        
        # Step 1: Remove DC offset
        signal_centered = raw_signal - np.mean(raw_signal)
        
        # Step 2: Bandpass filter (20-450 Hz)
        signal_bandpass = signal.filtfilt(
            self.b_bandpass, self.a_bandpass, signal_centered
        )
        
        # Step 3: Notch filter (50 Hz)
        signal_notched = signal.filtfilt(
            self.b_notch, self.a_notch, signal_bandpass
        )
        
        # Step 4: Full-wave rectification
        signal_rectified = np.abs(signal_notched)
        
        return signal_rectified
    
    def get_envelope(self, rectified_signal: np.ndarray) -> np.ndarray:
        """
        Extract signal envelope using low-pass filter.
        
        Args:
            rectified_signal: Rectified EMG signal
            
        Returns:
            Smoothed envelope signal
        """
        if len(rectified_signal) < 20:
            return rectified_signal
            
        envelope = signal.filtfilt(
            self.b_lowpass, self.a_lowpass, rectified_signal
        )
        return envelope
    
    def extract_features(self, window: np.ndarray) -> Dict[str, float]:
        """
        Extract time and frequency domain features from signal window.
        
        Args:
            window: Signal window (typically 100-300ms)
            
        Returns:
            Dictionary of features
        """
        features = {}
        
        # Ensure window is numpy array
        window = np.array(window)
        
        if len(window) < 10:
            # Return zeros for too-short windows
            return {name: 0.0 for name in self.feature_names}
        
        # === TIME DOMAIN FEATURES ===
        
        # Mean Absolute Value (MAV)
        # Average of absolute signal - indicates overall activation
        features['mav'] = np.mean(np.abs(window))
        
        # Root Mean Square (RMS)
        # Related to signal power
        features['rms'] = np.sqrt(np.mean(window ** 2))
        
        # Variance (VAR)
        # Signal variability
        features['var'] = np.var(window)
        
        # Standard Deviation (STD)
        features['std'] = np.std(window)
        
        # Waveform Length (WL)
        # Cumulative length of waveform - complexity measure
        features['wl'] = np.sum(np.abs(np.diff(window)))
        
        # Zero Crossings (ZC)
        # Number of times signal crosses zero - frequency indicator
        zero_crossings = np.where(np.diff(np.signbit(window)))[0]
        features['zc'] = len(zero_crossings)
        
        # Slope Sign Changes (SSC)
        # Number of times slope changes sign - complexity measure
        diff_signal = np.diff(window)
        slope_changes = np.where(np.diff(np.signbit(diff_signal)))[0]
        features['ssc'] = len(slope_changes)
        
        # Integrated EMG (IEMG)
        # Sum of absolute values - total muscle activity
        features['iemg'] = np.sum(np.abs(window))
        
        # MAV Slope (MAVS)
        # Rate of change of MAV - useful for transient detection
        half = len(window) // 2
        mav1 = np.mean(np.abs(window[:half]))
        mav2 = np.mean(np.abs(window[half:]))
        features['mav_slope'] = mav2 - mav1
        
        # Statistical features
        features['skewness'] = skew(window)
        features['kurtosis'] = kurtosis(window)
        
        # Peak value
        features['peak'] = np.max(np.abs(window))
        
        # === FREQUENCY DOMAIN FEATURES ===
        
        # Mean Frequency
        # Spectral centroid - shifts with fatigue
        fft_vals = np.abs(np.fft.rfft(window))
        freqs = np.fft.rfftfreq(len(window), 1/self.fs)
        
        if np.sum(fft_vals) > 0:
            features['mean_freq'] = np.sum(freqs * fft_vals) / np.sum(fft_vals)
        else:
            features['mean_freq'] = 0
        
        return features
    
    def get_feature_vector(self, window: np.ndarray) -> np.ndarray:
        """
        Extract features and return as numpy array.
        
        Args:
            window: Signal window
            
        Returns:
            Feature vector as numpy array
        """
        features = self.extract_features(window)
        return np.array([features[name] for name in self.feature_names])
    
    def get_multichannel_features(
        self, 
        windows: List[np.ndarray]
    ) -> np.ndarray:
        """
        Extract features from multiple EMG channels.
        
        Args:
            windows: List of signal windows (one per channel)
            
        Returns:
            Concatenated feature vector
        """
        all_features = []
        for window in windows:
            all_features.extend(self.get_feature_vector(window))
        return np.array(all_features)
    
    def segment_signal(
        self, 
        signal_data: np.ndarray, 
        window_ms: int = 200,
        overlap_ms: int = 100
    ) -> List[np.ndarray]:
        """
        Segment signal into overlapping windows.
        
        Args:
            signal_data: Full signal array
            window_ms: Window size in milliseconds
            overlap_ms: Overlap between windows in milliseconds
            
        Returns:
            List of signal windows
        """
        window_samples = int(window_ms * self.fs / 1000)
        overlap_samples = int(overlap_ms * self.fs / 1000)
        step_samples = window_samples - overlap_samples
        
        windows = []
        start = 0
        
        while start + window_samples <= len(signal_data):
            windows.append(signal_data[start:start + window_samples])
            start += step_samples
        
        return windows


class MultiChannelProcessor:
    """
    Process multiple EMG channels simultaneously.
    """
    
    def __init__(self, num_channels: int, sample_rate: int = 1000):
        """
        Initialize multi-channel processor.
        
        Args:
            num_channels: Number of EMG channels
            sample_rate: Sampling frequency
        """
        self.num_channels = num_channels
        self.processors = [
            EMGProcessor(sample_rate) for _ in range(num_channels)
        ]
    
    def preprocess_all(
        self, 
        raw_signals: List[np.ndarray]
    ) -> List[np.ndarray]:
        """
        Preprocess all channels.
        
        Args:
            raw_signals: List of raw signals (one per channel)
            
        Returns:
            List of processed signals
        """
        return [
            self.processors[i].preprocess(raw_signals[i])
            for i in range(self.num_channels)
        ]
    
    def extract_all_features(
        self, 
        windows: List[np.ndarray]
    ) -> np.ndarray:
        """
        Extract features from all channels.
        
        Args:
            windows: List of signal windows (one per channel)
            
        Returns:
            Combined feature vector
        """
        return self.processors[0].get_multichannel_features(windows)


# Utility functions

def calculate_snr(signal_data: np.ndarray, noise_data: np.ndarray) -> float:
    """
    Calculate Signal-to-Noise Ratio in dB.
    
    Args:
        signal_data: Signal during muscle contraction
        noise_data: Signal during rest (noise floor)
        
    Returns:
        SNR in decibels
    """
    signal_power = np.mean(signal_data ** 2)
    noise_power = np.mean(noise_data ** 2)
    
    if noise_power == 0:
        return float('inf')
    
    snr = 10 * np.log10(signal_power / noise_power)
    return snr


def detect_onset(
    signal_data: np.ndarray, 
    threshold_factor: float = 3.0,
    baseline_samples: int = 100
) -> Optional[int]:
    """
    Detect muscle activation onset.
    
    Args:
        signal_data: EMG signal
        threshold_factor: Multiplier for baseline std
        baseline_samples: Number of initial samples for baseline
        
    Returns:
        Index of onset, or None if not detected
    """
    baseline = signal_data[:baseline_samples]
    baseline_mean = np.mean(baseline)
    baseline_std = np.std(baseline)
    
    threshold = baseline_mean + threshold_factor * baseline_std
    
    above_threshold = np.where(np.abs(signal_data) > threshold)[0]
    
    if len(above_threshold) > 0:
        return above_threshold[0]
    return None


if __name__ == "__main__":
    # Test the processor
    import matplotlib.pyplot as plt
    
    # Generate synthetic EMG signal
    fs = 1000
    t = np.linspace(0, 2, 2 * fs)
    
    # Simulated muscle activation
    activation = np.zeros_like(t)
    activation[500:1000] = 1  # Activation from 0.5s to 1.0s
    activation[1200:1500] = 0.5  # Partial activation
    
    # Generate signal
    noise = np.random.randn(len(t)) * 0.1
    signal_component = activation * np.sin(2 * np.pi * 100 * t) * 0.5
    raw_emg = signal_component + noise
    
    # Add 50Hz interference
    power_line = 0.05 * np.sin(2 * np.pi * 50 * t)
    raw_emg += power_line
    
    # Process
    processor = EMGProcessor(fs)
    processed = processor.preprocess(raw_emg)
    envelope = processor.get_envelope(processed)
    
    # Plot results
    fig, axes = plt.subplots(4, 1, figsize=(12, 10))
    
    axes[0].plot(t, raw_emg, 'b', linewidth=0.5)
    axes[0].set_title('Raw EMG (with 50Hz interference)')
    axes[0].set_ylabel('Amplitude')
    
    axes[1].plot(t, processed, 'g', linewidth=0.5)
    axes[1].set_title('After Filtering + Rectification')
    axes[1].set_ylabel('Amplitude')
    
    axes[2].plot(t, envelope, 'r', linewidth=1)
    axes[2].set_title('Envelope')
    axes[2].set_ylabel('Amplitude')
    
    # Feature extraction on a window
    window = processed[500:700]
    features = processor.extract_features(window)
    
    feature_values = list(features.values())
    feature_names = list(features.keys())
    
    axes[3].bar(feature_names, feature_values)
    axes[3].set_title('Extracted Features (activation window)')
    axes[3].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('emg_processing_test.png', dpi=150)
    plt.show()
    
    print("\nFeatures extracted:")
    for name, value in features.items():
        print(f"  {name}: {value:.4f}")
```

### 7.3 Filter Characteristics

```
BANDPASS FILTER (20-450 Hz)
              
   Gain│
    1  │     ┌──────────────────┐
       │    ╱                    ╲
    0  │───╱──────────────────────╲───
       └──────────────────────────────►
          20                    450   Frequency (Hz)
          
Purpose: Pass EMG frequencies, reject DC and high-frequency noise


NOTCH FILTER (50 Hz)

   Gain│
    1  │───────────╲╱──────────────
       │           ││
    0  │           └┘
       └──────────────────────────────►
                   50            Frequency (Hz)
                   
Purpose: Remove power line interference (50Hz in India, 60Hz in US)
```

### 7.4 Feature Interpretation

| Feature | Description | Higher Value Means |
|---------|-------------|-------------------|
| MAV | Average absolute amplitude | Stronger muscle contraction |
| RMS | Signal power | More energy in contraction |
| WL | Total waveform length | More complex muscle activity |
| ZC | Zero crossing count | Higher frequency content |
| SSC | Slope changes | More complex waveform |
| IEMG | Integrated EMG | Greater total muscle effort |
| Mean Freq | Spectral centroid | Shifts lower with fatigue |

---

## 8. Dataset Collection

### 8.1 Gesture Set Definition

Start with 5 basic gestures that are distinguishable and useful:

| Gesture | Description | Practical Use |
|---------|-------------|---------------|
| Rest | Relaxed hand | Default state |
| Fist | Closed fist (power grip) | Gripping objects |
| Open | Fingers spread wide | Releasing objects |
| Pinch | Thumb + index finger | Picking small items |
| Point | Index finger extended | Pointing, pressing buttons |

### 8.2 Data Collection Protocol

Create file: `python/data_collection/collect_data.py`

```python
"""
EMG Dataset Collection Tool

Collects labeled EMG data for training gesture recognition model.
Includes visual feedback and quality checks.
"""

import serial
import numpy as np
import json
import time
import os
from datetime import datetime
from collections import deque
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import threading

# Import processor
import sys
sys.path.append('..')
from processing.emg_processor import EMGProcessor


class EMGDataCollector:
    """
    Interactive EMG data collection for gesture training.
    """
    
    # Gesture definitions
    GESTURES = {
        0: {'name': 'rest', 'instruction': 'Keep your hand relaxed'},
        1: {'name': 'fist', 'instruction': 'Make a tight fist'},
        2: {'name': 'open', 'instruction': 'Spread fingers wide'},
        3: {'name': 'pinch', 'instruction': 'Touch thumb to index finger'},
        4: {'name': 'point', 'instruction': 'Point with index finger'}
    }
    
    def __init__(
        self,
        port: str,
        baud_rate: int = 115200,
        sample_rate: int = 1000,
        num_channels: int = 2,
        window_ms: int = 200,
        samples_per_gesture: int = 100,
        output_dir: str = '../../data/datasets'
    ):
        """
        Initialize data collector.
        
        Args:
            port: Serial port
            baud_rate: Serial baud rate
            sample_rate: EMG sample rate in Hz
            num_channels: Number of EMG channels
            window_ms: Window size for feature extraction
            samples_per_gesture: Number of samples per gesture
            output_dir: Directory to save dataset
        """
        self.port = port
        self.baud_rate = baud_rate
        self.sample_rate = sample_rate
        self.num_channels = num_channels
        self.window_ms = window_ms
        self.window_samples = int(window_ms * sample_rate / 1000)
        self.samples_per_gesture = samples_per_gesture
        self.output_dir = output_dir
        
        # Serial connection
        self.ser = None
        
        # Processor
        self.processor = EMGProcessor(sample_rate)
        
        # Data buffers
        self.raw_buffer_ch1 = deque(maxlen=self.window_samples)
        self.raw_buffer_ch2 = deque(maxlen=self.window_samples)
        
        # Collection state
        self.is_collecting = False
        self.current_gesture = None
        
        # Dataset storage
        self.dataset = {
            'metadata': {
                'created': datetime.now().isoformat(),
                'sample_rate': sample_rate,
                'num_channels': num_channels,
                'window_ms': window_ms,
                'gestures': {k: v['name'] for k, v in self.GESTURES.items()}
            },
            'samples': []
        }
        
    def connect(self) -> bool:
        """Establish serial connection."""
        try:
            self.ser = serial.Serial(self.port, self.baud_rate, timeout=1)
            print(f"✓ Connected to {self.port}")
            
            # Wait for Arduino
            time.sleep(2)
            self.ser.reset_input_buffer()
            
            # Read any startup messages
            while self.ser.in_waiting:
                line = self.ser.readline().decode().strip()
                print(f"  Arduino: {line}")
            
            return True
            
        except serial.SerialException as e:
            print(f"✗ Failed to connect: {e}")
            return False
    
    def read_serial_data(self):
        """Background thread for reading serial data."""
        while self.is_collecting:
            if self.ser.in_waiting:
                try:
                    line = self.ser.readline().decode().strip()
                    parts = line.split(',')
                    
                    if len(parts) >= 3:
                        ch1 = float(parts[1])
                        ch2 = float(parts[2])
                        
                        self.raw_buffer_ch1.append(ch1)
                        self.raw_buffer_ch2.append(ch2)
                        
                except (ValueError, UnicodeDecodeError):
                    pass
    
    def get_current_features(self) -> dict:
        """Extract features from current buffer contents."""
        if len(self.raw_buffer_ch1) < self.window_samples:
            return None
        
        # Get window data
        window_ch1 = np.array(list(self.raw_buffer_ch1))
        window_ch2 = np.array(list(self.raw_buffer_ch2))
        
        # Process
        processed_ch1 = self.processor.preprocess(window_ch1)
        processed_ch2 = self.processor.preprocess(window_ch2)
        
        # Extract features
        features_ch1 = self.processor.get_feature_vector(processed_ch1)
        features_ch2 = self.processor.get_feature_vector(processed_ch2)
        
        # Combine
        combined_features = np.concatenate([features_ch1, features_ch2])
        
        return {
            'features': combined_features.tolist(),
            'raw_ch1': window_ch1.tolist(),
            'raw_ch2': window_ch2.tolist()
        }
    
    def check_signal_quality(self) -> dict:
        """Check if signal quality is acceptable."""
        if len(self.raw_buffer_ch1) < self.window_samples:
            return {'ok': False, 'message': 'Insufficient data'}
        
        window = np.array(list(self.raw_buffer_ch1))
        
        # Check for flatline
        if np.std(window) < 0.01:
            return {'ok': False, 'message': 'Signal flatline - check electrode'}
        
        # Check for saturation
        if np.max(window) > 3.2 or np.mean(window > 3.0) > 0.1:
            return {'ok': False, 'message': 'Signal saturated - reduce gain'}
        
        # Check for excessive noise (very high variance at rest)
        if np.std(window) > 1.5:
            return {'ok': False, 'message': 'Excessive noise - check connections'}
        
        return {'ok': True, 'message': 'Signal quality OK'}
    
    def collect_gesture_data(self, gesture_id: int, num_samples: int) -> list:
        """
        Collect multiple samples for a single gesture.
        
        Returns list of feature vectors.
        """
        gesture = self.GESTURES[gesture_id]
        samples = []
        
        print(f"\n{'='*50}")
        print(f"GESTURE: {gesture['name'].upper()}")
        print(f"{'='*50}")
        print(f"Instruction: {gesture['instruction']}")
        print(f"Collecting {num_samples} samples...")
        print()
        
        # Countdown
        for i in [3, 2, 1]:
            print(f"  Starting in {i}...", end='\r')
            time.sleep(1)
        print(f"  GO! Perform the gesture now")
        
        sample_count = 0
        retry_count = 0
        max_retries = 3
        
        while sample_count < num_samples:
            # Wait for buffer to fill
            time.sleep(self.window_ms / 1000 + 0.05)
            
            # Check signal quality
            quality = self.check_signal_quality()
            if not quality['ok']:
                retry_count += 1
                if retry_count >= max_retries:
                    print(f"\n  ⚠ Quality issue: {quality['message']}")
                    response = input("  Continue anyway? (y/n): ")
                    if response.lower() != 'y':
                        break
                    retry_count = 0
                continue
            
            # Extract features
            data = self.get_current_features()
            if data:
                sample = {
                    'gesture_id': gesture_id,
                    'gesture_name': gesture['name'],
                    'features': data['features'],
                    'timestamp': datetime.now().isoformat()
                }
                samples.append(sample)
                sample_count += 1
                
                # Progress indicator
                progress = sample_count / num_samples
                bar = '█' * int(progress * 30) + '░' * (30 - int(progress * 30))
                print(f"  [{bar}] {sample_count}/{num_samples}", end='\r')
                
                # Brief pause between samples
                time.sleep(0.1)
        
        print()
        return samples
    
    def run_collection_session(self):
        """Run complete data collection session."""
        if not self.connect():
            return
        
        print("\n" + "="*60)
        print("EMG GESTURE DATA COLLECTION")
        print("="*60)
        print(f"\nGestures to collect: {[g['name'] for g in self.GESTURES.values()]}")
        print(f"Samples per gesture: {self.samples_per_gesture}")
        print(f"Window size: {self.window_ms}ms")
        print()
        
        # Start serial reader thread
        self.is_collecting = True
        reader_thread = threading.Thread(target=self.read_serial_data)
        reader_thread.daemon = True
        reader_thread.start()
        
        # Wait for buffer to initialize
        print("Initializing... (keep arm relaxed)")
        time.sleep(2)
        
        # Signal quality check
        print("\nPerforming signal quality check...")
        quality = self.check_signal_quality()
        if not quality['ok']:
            print(f"⚠ Warning: {quality['message']}")
            response = input("Continue anyway? (y/n): ")
            if response.lower() != 'y':
                self.is_collecting = False
                return
        else:
            print(f"✓ {quality['message']}")
        
        # Collect each gesture
        all_samples = []
        
        for gesture_id in self.GESTURES.keys():
            # Rest between gestures
            if gesture_id > 0:
                print("\nRest for 10 seconds...")
                for i in range(10, 0, -1):
                    print(f"  {i}...", end='\r')
                    time.sleep(1)
            
            samples = self.collect_gesture_data(
                gesture_id, 
                self.samples_per_gesture
            )
            all_samples.extend(samples)
            
            print(f"✓ Collected {len(samples)} samples for '{self.GESTURES[gesture_id]['name']}'")
        
        # Stop collection
        self.is_collecting = False
        reader_thread.join(timeout=1)
        
        # Store samples
        self.dataset['samples'] = all_samples
        
        # Save dataset
        self.save_dataset()
        
        # Show summary
        self.print_summary()
        
        # Cleanup
        self.ser.close()
    
    def save_dataset(self):
        """Save dataset to JSON file."""
        os.makedirs(self.output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"emg_dataset_{timestamp}.json"
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w') as f:
            json.dump(self.dataset, f, indent=2)
        
        print(f"\n✓ Dataset saved to: {filepath}")
        print(f"  Total samples: {len(self.dataset['samples'])}")
    
    def print_summary(self):
        """Print collection summary."""
        print("\n" + "="*60)
        print("COLLECTION SUMMARY")
        print("="*60)
        
        # Count per gesture
        gesture_counts = {}
        for sample in self.dataset['samples']:
            name = sample['gesture_name']
            gesture_counts[name] = gesture_counts.get(name, 0) + 1
        
        for name, count in gesture_counts.items():
            print(f"  {name}: {count} samples")
        
        print(f"\nTotal: {len(self.dataset['samples'])} samples")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='EMG Data Collection')
    parser.add_argument('--port', type=str, required=True,
                        help='Serial port')
    parser.add_argument('--samples', type=int, default=100,
                        help='Samples per gesture')
    parser.add_argument('--channels', type=int, default=2,
                        help='Number of EMG channels')
    args = parser.parse_args()
    
    collector = EMGDataCollector(
        port=args.port,
        samples_per_gesture=args.samples,
        num_channels=args.channels
    )
    
    collector.run_collection_session()


if __name__ == "__main__":
    main()
```

### 8.3 Running Data Collection

```bash
# Start collection
python collect_data.py --port /dev/ttyUSB0 --samples 100

# Follow on-screen instructions:
# 1. Keep arm relaxed during initialization
# 2. Perform each gesture when prompted
# 3. Rest between gestures
# 4. Dataset will be saved automatically
```

### 8.4 Tips for Good Data Collection

| Aspect | Recommendation |
|--------|----------------|
| **Electrode prep** | Clean skin, apply gel, secure attachment |
| **Rest between gestures** | 10+ seconds to avoid fatigue |
| **Consistent effort** | Maintain similar force across samples |
| **Natural position** | Arm resting comfortably, not tensed |
| **Multiple sessions** | Collect over several days for variety |
| **Different positions** | Arm at side, on table, raised |

### 8.5 Dataset Validation

After collection, validate your dataset:

```python
"""Quick dataset validation"""

import json
import numpy as np
from collections import Counter

# Load dataset
with open('data/datasets/emg_dataset_XXXXXXXX.json', 'r') as f:
    dataset = json.load(f)

samples = dataset['samples']

# Check class balance
labels = [s['gesture_id'] for s in samples]
print("Class distribution:")
for label, count in sorted(Counter(labels).items()):
    print(f"  {dataset['metadata']['gestures'][str(label)]}: {count}")

# Check feature validity
features = np.array([s['features'] for s in samples])
print(f"\nFeature matrix shape: {features.shape}")
print(f"Any NaN values: {np.any(np.isnan(features))}")
print(f"Any Inf values: {np.any(np.isinf(features))}")
print(f"Feature ranges:")
for i in range(features.shape[1]):
    print(f"  Feature {i}: [{features[:, i].min():.4f}, {features[:, i].max():.4f}]")
```

---

## 9. Machine Learning Model

### 9.1 Model Architecture Options

| Model Type | Pros | Cons | Use Case |
|------------|------|------|----------|
| **Dense NN** | Simple, fast inference | Limited pattern capture | Good starting point |
| **1D CNN** | Learns temporal patterns | Needs more data | Better accuracy |
| **LSTM/GRU** | Handles sequences | Slow, complex | Sequential gestures |
| **Random Forest** | No tuning needed, interpretable | Less accurate | Baseline comparison |
| **SVM** | Works with small data | Slow training | Limited data scenarios |

We'll implement a **Dense Neural Network** — it's simple, fast, and works well for 5-gesture recognition.

### 9.2 Training Script

Create file: `python/training/train_model.py`

```python
"""
EMG Gesture Recognition Model Training

Trains a neural network to classify hand gestures from EMG features.
Outputs:
- Keras model (.h5)
- TensorFlow Lite model (.tflite)
- Feature scaler (.pkl)
"""

import numpy as np
import json
import os
from datetime import datetime
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    classification_report, 
    confusion_matrix,
    accuracy_score
)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.callbacks import (
    EarlyStopping, 
    ReduceLROnPlateau,
    ModelCheckpoint
)
import joblib
import matplotlib.pyplot as plt
import seaborn as sns


class GestureModelTrainer:
    """
    Trains and evaluates gesture recognition model.
    """
    
    def __init__(
        self,
        dataset_path: str,
        output_dir: str = '../../models',
        test_size: float = 0.2,
        random_state: int = 42
    ):
        """
        Initialize trainer.
        
        Args:
            dataset_path: Path to JSON dataset
            output_dir: Directory to save models
            test_size: Fraction of data for testing
            random_state: Random seed for reproducibility
        """
        self.dataset_path = dataset_path
        self.output_dir = output_dir
        self.test_size = test_size
        self.random_state = random_state
        
        # Will be set during load
        self.X = None
        self.y = None
        self.gesture_names = None
        self.num_features = None
        self.num_classes = None
        
        # Will be set during training
        self.scaler = None
        self.model = None
        self.history = None
        
    def load_dataset(self):
        """Load and parse dataset."""
        print("Loading dataset...")
        
        with open(self.dataset_path, 'r') as f:
            dataset = json.load(f)
        
        samples = dataset['samples']
        metadata = dataset['metadata']
        
        # Extract features and labels
        self.X = np.array([s['features'] for s in samples])
        self.y = np.array([s['gesture_id'] for s in samples])
        
        # Gesture names
        self.gesture_names = [
            metadata['gestures'][str(i)] 
            for i in range(len(metadata['gestures']))
        ]
        
        self.num_features = self.X.shape[1]
        self.num_classes = len(self.gesture_names)
        
        print(f"  Loaded {len(samples)} samples")
        print(f"  Features: {self.num_features}")
        print(f"  Classes: {self.gesture_names}")
        print(f"  Class distribution: {np.bincount(self.y)}")
    
    def prepare_data(self):
        """Split and scale data."""
        print("\nPreparing data...")
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=self.y  # Maintain class balance
        )
        
        print(f"  Training samples: {len(self.X_train)}")
        print(f"  Test samples: {len(self.X_test)}")
        
        # Scale features
        self.scaler = StandardScaler()
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        # Save scaler
        os.makedirs(self.output_dir, exist_ok=True)
        scaler_path = os.path.join(self.output_dir, 'emg_scaler.pkl')
        joblib.dump(self.scaler, scaler_path)
        print(f"  Scaler saved to: {scaler_path}")
    
    def build_model(self) -> keras.Model:
        """
        Build neural network model.
        
        Architecture designed for:
        - Fast inference on edge devices
        - Good accuracy with limited data
        - Regularization to prevent overfitting
        """
        model = keras.Sequential([
            # Input layer
            layers.Input(shape=(self.num_features,)),
            
            # First hidden layer
            layers.Dense(
                128,
                activation='relu',
                kernel_regularizer=regularizers.l2(0.001)
            ),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            # Second hidden layer
            layers.Dense(
                64,
                activation='relu',
                kernel_regularizer=regularizers.l2(0.001)
            ),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            
            # Third hidden layer
            layers.Dense(
                32,
                activation='relu'
            ),
            layers.Dropout(0.1),
            
            # Output layer
            layers.Dense(
                self.num_classes,
                activation='softmax'
            )
        ])
        
        # Compile
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train(self, epochs: int = 200, batch_size: int = 32):
        """Train the model."""
        print("\nBuilding model...")
        self.model = self.build_model()
        self.model.summary()
        
        # Callbacks
        callbacks = [
            # Stop if validation loss doesn't improve
            EarlyStopping(
                monitor='val_loss',
                patience=20,
                restore_best_weights=True,
                verbose=1
            ),
            # Reduce learning rate on plateau
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=10,
                min_lr=1e-6,
                verbose=1
            ),
            # Save best model
            ModelCheckpoint(
                os.path.join(self.output_dir, 'best_model.h5'),
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        print("\nTraining...")
        self.history = self.model.fit(
            self.X_train_scaled,
            self.y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            callbacks=callbacks,
            verbose=1
        )
        
        print("Training complete!")
    
    def evaluate(self):
        """Evaluate model on test set."""
        print("\nEvaluating on test set...")
        
        # Predictions
        y_pred_proba = self.model.predict(self.X_test_scaled)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Metrics
        accuracy = accuracy_score(self.y_test, y_pred)
        print(f"\nTest Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(
            self.y_test, 
            y_pred, 
            target_names=self.gesture_names
        ))
        
        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_pred)
        
        return {
            'accuracy': accuracy,
            'confusion_matrix': cm,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
    
    def save_models(self):
        """Save Keras and TFLite models."""
        print("\nSaving models...")
        
        # Keras model
        keras_path = os.path.join(self.output_dir, 'emg_gesture_model.h5')
        self.model.save(keras_path)
        print(f"  Keras model: {keras_path}")
        
        # TensorFlow Lite model (for edge deployment)
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        
        # Optimizations for smaller size
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        # Optional: Full integer quantization for even smaller size
        # converter.target_spec.supported_types = [tf.float16]
        
        tflite_model = converter.convert()
        
        tflite_path = os.path.join(self.output_dir, 'emg_gesture_model.tflite')
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        
        print(f"  TFLite model: {tflite_path}")
        print(f"  TFLite size: {len(tflite_model) / 1024:.2f} KB")
        
        # Save model info
        info = {
            'created': datetime.now().isoformat(),
            'gesture_names': self.gesture_names,
            'num_features': self.num_features,
            'num_classes': self.num_classes,
            'feature_names': [
                'mav_ch1', 'rms_ch1', 'var_ch1', 'std_ch1', 'wl_ch1',
                'zc_ch1', 'ssc_ch1', 'iemg_ch1', 'mav_slope_ch1',
                'skewness_ch1', 'kurtosis_ch1', 'peak_ch1', 'mean_freq_ch1',
                'mav_ch2', 'rms_ch2', 'var_ch2', 'std_ch2', 'wl_ch2',
                'zc_ch2', 'ssc_ch2', 'iemg_ch2', 'mav_slope_ch2',
                'skewness_ch2', 'kurtosis_ch2', 'peak_ch2', 'mean_freq_ch2'
            ]
        }
        
        info_path = os.path.join(self.output_dir, 'model_info.json')
        with open(info_path, 'w') as f:
            json.dump(info, f, indent=2)
        
        print(f"  Model info: {info_path}")
    
    def plot_results(self, eval_results: dict):
        """Generate and save result plots."""
        print("\nGenerating plots...")
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # Training history - Loss
        axes[0, 0].plot(self.history.history['loss'], label='Train')
        axes[0, 0].plot(self.history.history['val_loss'], label='Validation')
        axes[0, 0].set_title('Model Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Training history - Accuracy
        axes[0, 1].plot(self.history.history['accuracy'], label='Train')
        axes[0, 1].plot(self.history.history['val_accuracy'], label='Validation')
        axes[0, 1].set_title('Model Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Confusion matrix
        sns.heatmap(
            eval_results['confusion_matrix'],
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=self.gesture_names,
            yticklabels=self.gesture_names,
            ax=axes[1, 0]
        )
        axes[1, 0].set_title('Confusion Matrix')
        axes[1, 0].set_xlabel('Predicted')
        axes[1, 0].set_ylabel('True')
        
        # Per-class accuracy
        cm = eval_results['confusion_matrix']
        per_class_acc = cm.diagonal() / cm.sum(axis=1)
        
        colors = ['green' if acc > 0.9 else 'orange' if acc > 0.7 else 'red' 
                  for acc in per_class_acc]
        
        axes[1, 1].barh(self.gesture_names, per_class_acc, color=colors)
        axes[1, 1].set_xlim(0, 1)
        axes[1, 1].set_title('Per-Class Accuracy')
        axes[1, 1].set_xlabel('Accuracy')
        axes[1, 1].axvline(x=0.9, color='green', linestyle='--', alpha=0.5)
        axes[1, 1].axvline(x=0.7, color='orange', linestyle='--', alpha=0.5)
        
        for i, (acc, name) in enumerate(zip(per_class_acc, self.gesture_names)):
            axes[1, 1].text(acc + 0.02, i, f'{acc:.1%}', va='center')
        
        plt.tight_layout()
        
        plot_path = os.path.join(self.output_dir, 'training_results.png')
        plt.savefig(plot_path, dpi=150)
        print(f"  Plot saved: {plot_path}")
        
        plt.show()
    
    def run(self):
        """Run complete training pipeline."""
        self.load_dataset()
        self.prepare_data()
        self.train()
        eval_results = self.evaluate()
        self.save_models()
        self.plot_results(eval_results)
        
        print("\n" + "="*60)
        print("TRAINING COMPLETE")
        print("="*60)
        print(f"Final Test Accuracy: {eval_results['accuracy']:.1%}")
        print(f"Models saved to: {self.output_dir}")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train EMG Gesture Model')
    parser.add_argument('--dataset', type=str, required=True,
                        help='Path to dataset JSON file')
    parser.add_argument('--output', type=str, default='../../models',
                        help='Output directory for models')
    parser.add_argument('--epochs', type=int, default=200,
                        help='Maximum training epochs')
    args = parser.parse_args()
    
    trainer = GestureModelTrainer(
        dataset_path=args.dataset,
        output_dir=args.output
    )
    
    trainer.run()


if __name__ == "__main__":
    main()
```

### 9.3 Running Training

```bash
# Train model
python train_model.py --dataset ../data/datasets/emg_dataset_XXXXXXXX.json

# Output files:
# - models/emg_gesture_model.h5       (Keras model)
# - models/emg_gesture_model.tflite   (TFLite for edge)
# - models/emg_scaler.pkl             (Feature scaler)
# - models/model_info.json            (Model metadata)
# - models/training_results.png       (Visualization)
```

### 9.4 Expected Results

With 100 samples per gesture (500 total), you should see:

| Metric | Expected Range |
|--------|----------------|
| Training accuracy | 95-99% |
| Validation accuracy | 85-95% |
| Test accuracy | 80-92% |
| TFLite model size | 20-50 KB |
| Inference time | <5ms |

### 9.5 Improving Accuracy

If accuracy is low, try:

| Issue | Solution |
|-------|----------|
| Underfitting (<70%) | More layers, more neurons, longer training |
| Overfitting (train >> val) | More dropout, more data, data augmentation |
| Class imbalance | Collect more samples for weak classes |
| Confused classes | Better electrode placement, more channels |
| High variance | Collect data across multiple sessions |

---

## 10. Real-Time Inference System

### 10.1 Real-Time Classifier

Create file: `python/inference/realtime_classifier.py`

```python
"""
Real-Time EMG Gesture Classifier

Runs continuous gesture recognition using trained model.
Outputs gesture predictions for prosthetic hand control.
"""

import numpy as np
import serial
import json
import time
import threading
from collections import deque
from typing import Callable, Optional
import tensorflow as tf
import joblib

import sys
sys.path.append('..')
from processing.emg_processor import EMGProcessor


class RealtimeGestureClassifier:
    """
    Real-time EMG gesture classification system.
    """
    
    def __init__(
        self,
        model_path: str,
        scaler_path: str,
        model_info_path: str,
        serial_port: str,
        baud_rate: int = 115200,
        sample_rate: int = 1000,
        window_ms: int = 200,
        confidence_threshold: float = 0.7,
        smoothing_window: int = 3
    ):
        """
        Initialize classifier.
        
        Args:
            model_path: Path to TFLite model
            scaler_path: Path to feature scaler
            model_info_path: Path to model info JSON
            serial_port: Serial port for EMG data
            baud_rate: Serial baud rate
            sample_rate: EMG sampling rate
            window_ms: Classification window in ms
            confidence_threshold: Minimum confidence for prediction
            smoothing_window: Number of predictions to smooth
        """
        self.serial_port = serial_port
        self.baud_rate = baud_rate
        self.sample_rate = sample_rate
        self.window_ms = window_ms
        self.window_samples = int(window_ms * sample_rate / 1000)
        self.confidence_threshold = confidence_threshold
        self.smoothing_window = smoothing_window
        
        # Load model
        print("Loading model...")
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        # Load scaler
        self.scaler = joblib.load(scaler_path)
        
        # Load model info
        with open(model_info_path, 'r') as f:
            info = json.load(f)
        self.gesture_names = info['gesture_names']
        print(f"Gestures: {self.gesture_names}")
        
        # Signal processor
        self.processor = EMGProcessor(sample_rate)
        
        # Data buffers
        self.buffer_ch1 = deque(maxlen=self.window_samples)
        self.buffer_ch2 = deque(maxlen=self.window_samples)
        
        # Prediction smoothing
        self.prediction_history = deque(maxlen=smoothing_window)
        
        # State
        self.is_running = False
        self.current_gesture = 'rest'
        self.current_confidence = 0.0
        self.ser = None
        
        # Callbacks
        self.on_gesture_change: Optional[Callable] = None
        self.on_prediction: Optional[Callable] = None
        
    def connect(self) -> bool:
        """Connect to serial port."""
        try:
            self.ser = serial.Serial(self.serial_port, self.baud_rate, timeout=1)
            print(f"Connected to {self.serial_port}")
            time.sleep(2)
            self.ser.reset_input_buffer()
            return True
        except serial.SerialException as e:
            print(f"Connection failed: {e}")
            return False
    
    def _read_serial(self):
        """Background thread for serial reading."""
        while self.is_running:
            if self.ser and self.ser.in_waiting:
                try:
                    line = self.ser.readline().decode().strip()
                    parts = line.split(',')
                    
                    if len(parts) >= 3:
                        ch1 = float(parts[1])
                        ch2 = float(parts[2])
                        
                        self.buffer_ch1.append(ch1)
                        self.buffer_ch2.append(ch2)
                        
                except (ValueError, UnicodeDecodeError):
                    pass
    
    def _predict(self, features: np.ndarray) -> tuple:
        """
        Run model inference.
        
        Returns:
            (gesture_index, probabilities)
        """
        # Scale features
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        
        # Set input
        self.interpreter.set_tensor(
            self.input_details[0]['index'],
            features_scaled.astype(np.float32)
        )
        
        # Run inference
        self.interpreter.invoke()
        
        # Get output
        probabilities = self.interpreter.get_tensor(
            self.output_details[0]['index']
        )[0]
        
        return np.argmax(probabilities), probabilities
    
    def _smooth_prediction(self, probabilities: np.ndarray) -> tuple:
        """
        Apply temporal smoothing to reduce jitter.
        
        Returns:
            (gesture_index, confidence, smoothed_probabilities)
        """
        self.prediction_history.append(probabilities)
        
        # Average over history
        avg_probs = np.mean(list(self.prediction_history), axis=0)
        
        gesture_idx = np.argmax(avg_probs)
        confidence = avg_probs[gesture_idx]
        
        return gesture_idx, confidence, avg_probs
    
    def _classification_loop(self):
        """Main classification loop."""
        last_classification_time = time.time()
        classification_interval = self.window_ms / 2000  # Half window overlap
        
        previous_gesture = 'rest'
        
        while self.is_running:
            current_time = time.time()
            
            # Classify at regular intervals
            if current_time - last_classification_time >= classification_interval:
                last_classification_time = current_time
                
                # Check buffer
                if len(self.buffer_ch1) >= self.window_samples:
                    # Get windows
                    window_ch1 = np.array(list(self.buffer_ch1))
                    window_ch2 = np.array(list(self.buffer_ch2))
                    
                    # Process
                    processed_ch1 = self.processor.preprocess(window_ch1)
                    processed_ch2 = self.processor.preprocess(window_ch2)
                    
                    # Extract features
                    features_ch1 = self.processor.get_feature_vector(processed_ch1)
                    features_ch2 = self.processor.get_feature_vector(processed_ch2)
                    features = np.concatenate([features_ch1, features_ch2])
                    
                    # Predict
                    gesture_idx, probabilities = self._predict(features)
                    
                    # Smooth
                    gesture_idx, confidence, smooth_probs = self._smooth_prediction(
                        probabilities
                    )
                    
                    gesture_name = self.gesture_names[gesture_idx]
                    
                    # Update state
                    self.current_confidence = confidence
                    
                    # Apply confidence threshold
                    if confidence >= self.confidence_threshold:
                        self.current_gesture = gesture_name
                        
                        # Check for gesture change
                        if gesture_name != previous_gesture:
                            previous_gesture = gesture_name
                            
                            if self.on_gesture_change:
                                self.on_gesture_change(
                                    gesture_name, 
                                    confidence
                                )
                    
                    # Prediction callback
                    if self.on_prediction:
                        self.on_prediction(
                            gesture_name,
                            confidence,
                            smooth_probs
                        )
            
            time.sleep(0.001)  # Prevent CPU spinning
    
    def start(self):
        """Start real-time classification."""
        if not self.connect():
            return
        
        self.is_running = True
        
        # Start threads
        reader_thread = threading.Thread(target=self._read_serial)
        reader_thread.daemon = True
        reader_thread.start()
        
        classifier_thread = threading.Thread(target=self._classification_loop)
        classifier_thread.daemon = True
        classifier_thread.start()
        
        print("\nReal-time classification started.")
        print(f"Confidence threshold: {self.confidence_threshold}")
        print("Press Ctrl+C to stop.\n")
        
        return reader_thread, classifier_thread
    
    def stop(self):
        """Stop classification."""
        self.is_running = False
        if self.ser:
            self.ser.close()
        print("Classification stopped.")
    
    def run_interactive(self):
        """Run with console output."""
        
        def on_prediction(gesture, confidence, probs):
            # Build probability bar
            bar = ""
            for i, (name, prob) in enumerate(zip(self.gesture_names, probs)):
                if i == np.argmax(probs):
                    bar += f" [{name}: {'█' * int(prob * 10)}{' ' * (10 - int(prob * 10))} {prob:.0%}]"
                else:
                    bar += f" {name}: {prob:.0%}"
            
            # Highlight if above threshold
            if confidence >= self.confidence_threshold:
                indicator = "●"
            else:
                indicator = "○"
            
            print(f"\r{indicator} {gesture:10} ({confidence:.0%}){bar}    ", end='')
        
        def on_change(gesture, confidence):
            print(f"\n>>> GESTURE CHANGED: {gesture.upper()} ({confidence:.0%})")
        
        self.on_prediction = on_prediction
        self.on_gesture_change = on_change
        
        try:
            threads = self.start()
            if threads:
                while True:
                    time.sleep(0.1)
        except KeyboardInterrupt:
            print("\n")
            self.stop()


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Real-time Gesture Classifier')
    parser.add_argument('--port', type=str, required=True,
                        help='Serial port')
    parser.add_argument('--model', type=str, default='../../models/emg_gesture_model.tflite',
                        help='Path to TFLite model')
    parser.add_argument('--scaler', type=str, default='../../models/emg_scaler.pkl',
                        help='Path to scaler')
    parser.add_argument('--info', type=str, default='../../models/model_info.json',
                        help='Path to model info')
    parser.add_argument('--threshold', type=float, default=0.7,
                        help='Confidence threshold')
    args = parser.parse_args()
    
    classifier = RealtimeGestureClassifier(
        model_path=args.model,
        scaler_path=args.scaler,
        model_info_path=args.info,
        serial_port=args.port,
        confidence_threshold=args.threshold
    )
    
    classifier.run_interactive()


if __name__ == "__main__":
    main()
```

### 10.2 Running Real-Time Inference

```bash
python realtime_classifier.py --port /dev/ttyUSB0 --threshold 0.7

# Output:
# ● fist       (92%) [fist: ██████████ 92%] rest: 3% open: 2% pinch: 2% point: 1%
# >>> GESTURE CHANGED: FIST (92%)
```

---

## 11. Prosthetic Hand Integration

### 11.1 Servo Control Arduino Code

Create file: `arduino/servo_controller/servo_controller.ino`

```cpp
/*
 * Prosthetic Hand Servo Controller
 * 
 * Receives gesture commands via Serial and controls finger servos.
 * Compatible with InMoov hand or similar servo-based prosthetics.
 */

#include <ESP32Servo.h>

// Servo pins (adjust for your wiring)
const int THUMB_PIN = 13;
const int INDEX_PIN = 12;
const int MIDDLE_PIN = 14;
const int RING_PIN = 27;
const int PINKY_PIN = 26;

// Servo objects
Servo thumbServo;
Servo indexServo;
Servo middleServo;
Servo ringServo;
Servo pinkyServo;

// Servo positions
const int OPEN_POS = 0;    // Finger extended
const int CLOSED_POS = 180; // Finger flexed

// Current positions (for smooth movement)
int thumbPos = OPEN_POS;
int indexPos = OPEN_POS;
int middlePos = OPEN_POS;
int ringPos = OPEN_POS;
int pinkyPos = OPEN_POS;

// Movement speed (lower = slower)
const int MOVE_DELAY = 10;  // ms between degrees

void setup() {
  Serial.begin(115200);
  
  // Attach servos
  thumbServo.attach(THUMB_PIN);
  indexServo.attach(INDEX_PIN);
  middleServo.attach(MIDDLE_PIN);
  ringServo.attach(RING_PIN);
  pinkyServo.attach(PINKY_PIN);
  
  // Initialize to open position
  setAllFingers(OPEN_POS);
  
  Serial.println("SERVO_CONTROLLER_READY");
  Serial.println("Commands: REST, FIST, OPEN, PINCH, POINT");
}

void setAllFingers(int position) {
  thumbServo.write(position);
  indexServo.write(position);
  middleServo.write(position);
  ringServo.write(position);
  pinkyServo.write(position);
  
  thumbPos = position;
  indexPos = position;
  middlePos = position;
  ringPos = position;
  pinkyPos = position;
}

void smoothMove(Servo& servo, int& currentPos, int targetPos) {
  if (currentPos < targetPos) {
    for (int i = currentPos; i <= targetPos; i++) {
      servo.write(i);
      delay(MOVE_DELAY);
    }
  } else {
    for (int i = currentPos; i >= targetPos; i--) {
      servo.write(i);
      delay(MOVE_DELAY);
    }
  }
  currentPos = targetPos;
}

void executeGesture(String gesture) {
  gesture.trim();
  gesture.toUpperCase();
  
  Serial.print("Executing: ");
  Serial.println(gesture);
  
  if (gesture == "REST" || gesture == "OPEN") {
    // All fingers open
    setAllFingers(OPEN_POS);
  }
  else if (gesture == "FIST") {
    // All fingers closed
    setAllFingers(CLOSED_POS);
  }
  else if (gesture == "PINCH") {
    // Thumb + index closed, others open
    thumbServo.write(CLOSED_POS);
    indexServo.write(CLOSED_POS);
    middleServo.write(OPEN_POS);
    ringServo.write(OPEN_POS);
    pinkyServo.write(OPEN_POS);
    
    thumbPos = CLOSED_POS;
    indexPos = CLOSED_POS;
    middlePos = OPEN_POS;
    ringPos = OPEN_POS;
    pinkyPos = OPEN_POS;
  }
  else if (gesture == "POINT") {
    // Index extended, others closed
    thumbServo.write(CLOSED_POS);
    indexServo.write(OPEN_POS);
    middleServo.write(CLOSED_POS);
    ringServo.write(CLOSED_POS);
    pinkyServo.write(CLOSED_POS);
    
    thumbPos = CLOSED_POS;
    indexPos = OPEN_POS;
    middlePos = CLOSED_POS;
    ringPos = CLOSED_POS;
    pinkyPos = CLOSED_POS;
  }
  else {
    Serial.println("Unknown gesture");
  }
  
  Serial.println("GESTURE_COMPLETE");
}

void loop() {
  if (Serial.available() > 0) {
    String command = Serial.readStringUntil('\n');
    executeGesture(command);
  }
}
```

### 11.2 Prosthetic Controller (Python)

Create file: `python/inference/prosthetic_controller.py`

```python
"""
Prosthetic Hand Controller

Integrates EMG gesture recognition with servo control.
"""

import serial
import time
from realtime_classifier import RealtimeGestureClassifier


class ProstheticController:
    """
    Complete prosthetic hand control system.
    """
    
    def __init__(
        self,
        emg_port: str,
        servo_port: str,
        model_path: str,
        scaler_path: str,
        model_info_path: str,
        confidence_threshold: float = 0.8
    ):
        """
        Initialize controller.
        
        Args:
            emg_port: Serial port for EMG sensors
            servo_port: Serial port for servo controller
            model_path: Path to gesture model
            scaler_path: Path to feature scaler
            model_info_path: Path to model info
            confidence_threshold: Minimum confidence for action
        """
        # EMG classifier
        self.classifier = RealtimeGestureClassifier(
            model_path=model_path,
            scaler_path=scaler_path,
            model_info_path=model_info_path,
            serial_port=emg_port,
            confidence_threshold=confidence_threshold
        )
        
        # Servo controller
        self.servo_port = servo_port
        self.servo_serial = None
        
        # State
        self.current_gesture = 'rest'
        self.is_running = False
        
    def connect_servo(self) -> bool:
        """Connect to servo controller."""
        try:
            self.servo_serial = serial.Serial(self.servo_port, 115200, timeout=1)
            print(f"Servo controller connected on {self.servo_port}")
            
            time.sleep(2)
            
            # Wait for ready message
            while self.servo_serial.in_waiting:
                line = self.servo_serial.readline().decode().strip()
                print(f"  Servo: {line}")
            
            return True
            
        except serial.SerialException as e:
            print(f"Servo connection failed: {e}")
            return False
    
    def send_gesture_command(self, gesture: str):
        """Send gesture command to servo controller."""
        if self.servo_serial and self.servo_serial.is_open:
            command = f"{gesture.upper()}\n"
            self.servo_serial.write(command.encode())
            print(f"  → Servo command: {gesture.upper()}")
    
    def on_gesture_change(self, gesture: str, confidence: float):
        """Callback when gesture changes."""
        if gesture != self.current_gesture:
            print(f"\n[{time.strftime('%H:%M:%S')}] "
                  f"Gesture: {gesture.upper()} ({confidence:.0%})")
            
            self.current_gesture = gesture
            self.send_gesture_command(gesture)
    
    def run(self):
        """Run the complete system."""
        print("\n" + "="*60)
        print("PROSTHETIC HAND CONTROLLER")
        print("="*60)
        
        # Connect servo controller
        if not self.connect_servo():
            print("Warning: Running without servo controller")
        
        # Set up callback
        self.classifier.on_gesture_change = self.on_gesture_change
        
        # Start classifier
        try:
            self.classifier.start()
            
            print("\nSystem running. Press Ctrl+C to stop.")
            print("Try these gestures: REST, FIST, OPEN, PINCH, POINT\n")
            
            while True:
                time.sleep(0.1)
                
        except KeyboardInterrupt:
            print("\nShutting down...")
            self.classifier.stop()
            
            if self.servo_serial:
                # Return to rest position
                self.send_gesture_command('rest')
                time.sleep(1)
                self.servo_serial.close()
            
            print("Controller stopped.")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Prosthetic Hand Controller')
    parser.add_argument('--emg-port', type=str, required=True,
                        help='EMG sensor serial port')
    parser.add_argument('--servo-port', type=str, required=True,
                        help='Servo controller serial port')
    parser.add_argument('--model', type=str, default='../../models/emg_gesture_model.tflite')
    parser.add_argument('--scaler', type=str, default='../../models/emg_scaler.pkl')
    parser.add_argument('--info', type=str, default='../../models/model_info.json')
    parser.add_argument('--threshold', type=float, default=0.8)
    args = parser.parse_args()
    
    controller = ProstheticController(
        emg_port=args.emg_port,
        servo_port=args.servo_port,
        model_path=args.model,
        scaler_path=args.scaler,
        model_info_path=args.info,
        confidence_threshold=args.threshold
    )
    
    controller.run()


if __name__ == "__main__":
    main()
```

### 11.3 Running the Complete System

```bash
# Connect:
# - EMG sensors to one ESP32 (e.g., /dev/ttyUSB0)
# - Servo controller to another ESP32/Arduino (e.g., /dev/ttyUSB1)

python prosthetic_controller.py \
    --emg-port /dev/ttyUSB0 \
    --servo-port /dev/ttyUSB1 \
    --threshold 0.8
```

### 11.4 3D Printed Prosthetic Hand Options

| Design | Link | Features |
|--------|------|----------|
| **InMoov Hand** | inmoov.fr | Full-size, detailed, proven design |
| **Ada Hand V1.1** | openbionicslabs.com | Compact, affordable |
| **Thingiverse Options** | thingiverse.com/search?q=prosthetic+hand | Various community designs |

**Materials:**
- PLA or PETG filament
- Fishing line or cables for tendons
- SG90 or MG90S servo motors (₹100-150 each)

---

## 12. Testing & Validation

### 12.1 Unit Tests

```python
"""tests/test_processor.py"""

import numpy as np
import pytest
from processing.emg_processor import EMGProcessor

def test_preprocess_removes_dc():
    processor = EMGProcessor(1000)
    signal = np.ones(1000) * 2.5  # DC signal
    processed = processor.preprocess(signal)
    assert np.abs(np.mean(processed)) < 0.1

def test_feature_extraction():
    processor = EMGProcessor(1000)
    signal = np.random.randn(200)
    features = processor.extract_features(signal)
    
    assert 'mav' in features
    assert 'rms' in features
    assert features['mav'] >= 0
    assert features['rms'] >= 0

def test_feature_vector_length():
    processor = EMGProcessor(1000)
    signal = np.random.randn(200)
    vector = processor.get_feature_vector(signal)
    
    assert len(vector) == 13  # Expected number of features
```

### 12.2 System Validation Checklist

| Test | Pass Criteria |
|------|---------------|
| Signal acquisition | Clean waveform visible in real-time |
| Feature extraction | No NaN or Inf values |
| Model accuracy | >80% on test set |
| Inference latency | <100ms end-to-end |
| Gesture transition | <500ms response time |
| False positive rate | <5% during rest |
| Servo response | Correct gesture execution |

### 12.3 User Testing Protocol

1. **Baseline test**: User performs each gesture 10 times
2. **Accuracy check**: Record prediction accuracy
3. **Timing test**: Measure gesture-to-motion delay
4. **Fatigue test**: 30-minute continuous use
5. **Reattachment test**: Remove and reattach electrodes, retest

---

## 13. Troubleshooting Guide

### 13.1 Signal Problems

| Problem | Symptoms | Solution |
|---------|----------|----------|
| No signal | Flatline | Check connections, electrode gel |
| 50Hz noise | Regular sine wave | Improve grounding, add notch filter |
| Saturation | Stuck at max voltage | Reduce gain, move electrodes |
| Baseline drift | Slowly changing baseline | High-pass filter, secure electrodes |
| Motion artifacts | Spikes during movement | Stabilize electrode position |

### 13.2 Classification Problems

| Problem | Symptoms | Solution |
|---------|----------|----------|
| Low accuracy | Random predictions | More training data, better features |
| Class confusion | Two gestures confused | Adjust electrode placement |
| High false positives | Activations during rest | Increase confidence threshold |
| Slow response | Delayed predictions | Reduce smoothing window |

### 13.3 Hardware Problems

| Problem | Symptoms | Solution |
|---------|----------|----------|
| Serial connection | No data | Check port, baud rate |
| ADC noise | Inconsistent readings | Add capacitors, shielding |
| Servo jitter | Shaky movements | Better power supply, PWM filtering |
| ESP32 brownout | Random resets | Separate power for servos |

---

## 14. Future Enhancements

### 14.1 Short-term Improvements

1. **Multi-channel EMG (4-8 sensors)**: Better gesture discrimination
2. **Proportional control**: Grip force from signal amplitude
3. **Online adaptation**: Model updates with user feedback
4. **Mobile app**: Bluetooth control via smartphone

### 14.2 Advanced Features

1. **Transfer learning**: Pre-trained models for new users
2. **Sensor fusion**: Combine EMG with IMU for arm position
3. **Pattern prediction**: Anticipate user intent
4. **Haptic feedback**: Vibration motors for sensory feedback

### 14.3 Research Directions

1. **Deep learning**: CNN/LSTM for raw signal processing
2. **High-density EMG**: More electrodes for finger control
3. **Implantable sensors**: For better signal quality
4. **Brain-computer interface**: Direct neural control

---

## 15. Resources & References

### 15.1 Organizations in India

| Organization | Contact | Focus |
|--------------|---------|-------|
| BMVSS (Jaipur Foot) | jaipurfoot.org | Prosthetic limb fitment |
| ALIMCO | alimco.in | Government manufacturing |
| Mobility India | mobility-india.org | Rehabilitation services |
| IIT Madras TTK Center | iitm.ac.in | Research |

### 15.2 Open Source Projects

| Project | Link | Description |
|---------|------|-------------|
| OpenBionics | openbionics.org | Open prosthetic designs |
| InMoov | inmoov.fr | Full humanoid robot hand |
| MyoWare | myoware.com | EMG sensor ecosystem |
| TensorFlow Lite | tensorflow.org/lite | Edge ML deployment |

### 15.3 Research Papers

1. Phinyomark, A. et al. (2012). "Feature reduction and selection for EMG signal classification"
2. Scheme, E. & Englehart, K. (2011). "Electromyogram pattern recognition for control of powered upper-limb prostheses"
3. Atzori, M. et al. (2014). "Electromyography data for non-invasive naturally-controlled robotic hand prostheses"

### 15.4 Online Courses

| Course | Platform | Topic |
|--------|----------|-------|
| Biosignal Processing | Coursera | EMG analysis |
| TensorFlow for Deep Learning | edX | ML deployment |
| Arduino Fundamentals | Arduino.cc | Hardware basics |

### 15.5 Community

- Reddit: r/prosthetics, r/biomedical
- Discord: OpenBionics community
- GitHub: Search "emg prosthetic"

---

## Appendix A: Complete File Structure

```
emg_prosthetic_project/
│
├── arduino/
│   ├── emg_reader/
│   │   └── emg_reader.ino
│   └── servo_controller/
│       └── servo_controller.ino
│
├── python/
│   ├── data_collection/
│   │   ├── collect_data.py
│   │   └── visualize_signal.py
│   │
│   ├── processing/
│   │   └── emg_processor.py
│   │
│   ├── training/
│   │   └── train_model.py
│   │
│   ├── inference/
│   │   ├── realtime_classifier.py
│   │   └── prosthetic_controller.py
│   │
│   └── tests/
│       └── test_processor.py
│
├── models/
│   ├── emg_gesture_model.h5
│   ├── emg_gesture_model.tflite
│   ├── emg_scaler.pkl
│   └── model_info.json
│
├── data/
│   └── datasets/
│       └── emg_dataset_XXXXXXXX_XXXXXX.json
│
├── docs/
│   └── electrode_placement.md
│
├── requirements.txt
└── README.md
```

---

## Appendix B: Quick Start Commands

```bash
# 1. Setup
python -m venv emg_env
source emg_env/bin/activate
pip install -r requirements.txt

# 2. Visualize signal
python python/data_collection/visualize_signal.py --port /dev/ttyUSB0

# 3. Collect data
python python/data_collection/collect_data.py --port /dev/ttyUSB0 --samples 100

# 4. Train model
python python/training/train_model.py --dataset data/datasets/emg_dataset_*.json

# 5. Test real-time
python python/inference/realtime_classifier.py --port /dev/ttyUSB0

# 6. Run full system
python python/inference/prosthetic_controller.py \
    --emg-port /dev/ttyUSB0 \
    --servo-port /dev/ttyUSB1
```

---

**Document Version**: 1.0
**Last Updated**: January 2026
**Author**: AI-assisted technical documentation

---

*This guide is open source. Contributions welcome.*
