from setuptools import setup, find_packages

setup(
    name="trainpace",
    version="0.1.0",
    description="Curriculum learning data scoring and sampling for ML training",
    author="Joshua Nishanth Tarun A",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
        "torch>=2.0.0",
    ],
    extras_require={
        "demo": [
            "matplotlib>=3.7.0",
        ],
    },
)
