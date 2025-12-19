# Gazecursor

**Gazecursor** is a software system that maps human eye gaze to on-screen cursor positions, enabling hands-free pointing, interaction, and accessibility-driven control of graphical user interfaces.

The project focuses on **accurate gaze-to-screen mapping**, low-latency inference, and modular integration with different eye-tracking or vision-based gaze estimation backends.

---

## Architecture Overview
![Architecture Diagram](assets/flowchart.drawio.png)

---

## Demo
![Demo Video](https://raw.githubusercontent.com/DragMaid/Gaze-Cursor/main/assets/gazetracker.mp4)

---

## Installation
A Makefile is already included for easy installation. Simply run:
```bash
make install
make run
```
This will set up the necessary environment and launch the Gazecursor application.