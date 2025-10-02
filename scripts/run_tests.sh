#!/bin/bash
echo "Running VASE-Agent tests..."
pytest tests/ -v --cov=vase_agent
