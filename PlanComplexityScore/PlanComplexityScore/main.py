#!/usr/bin/env python3
"""
Plan Complexity Score
======================
A QA-risk decision-support tool for radiotherapy physicists.

Run with:
    python main.py

First run will bootstrap a demo regression model trained on synthetic data
(a few seconds). See README.md and the in-app "Methodology" tab before
using this for anything beyond demonstration/triage purposes.
"""
from gui.app import main

if __name__ == "__main__":
    main()
