from setuptools import setup, find_packages

setup(
    name="vase-agent",
    version="0.1.0",
    author="Your Name",
    description="A unified framework for accountable and safe RL",
    packages=find_packages(exclude=["tests", "examples"]),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "flask>=2.3.0",
        "flask-socketio>=5.3.0",
        "psutil>=5.9.0",
    ],
    extras_require={
        "dev": ["pytest>=7.4.0", "black>=23.7.0"],
        "all": ["wandb>=0.15.0"],
    },
)
