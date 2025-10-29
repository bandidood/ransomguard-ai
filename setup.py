from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="ransomguard-ai",
    version="0.1.0",
    author="RansomGuard Team",
    description="ML-based ransomware detection system with behavioral analysis",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/ransomguard-ai",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Topic :: Security",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.9",
    install_requires=[
        "scikit-learn>=1.4.0",
        "tensorflow>=2.15.0",
        "pandas>=2.1.4",
        "numpy>=1.26.3",
        "flask>=3.0.0",
        "psutil>=5.9.7",
        "matplotlib>=3.8.2",
        "seaborn>=0.13.1",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.3",
            "pytest-cov>=4.1.0",
            "black>=23.12.1",
            "flake8>=7.0.0",
            "isort>=5.13.2",
        ],
    },
    entry_points={
        "console_scripts": [
            "ransomguard=src.api.app:main",
            "ransomguard-monitor=src.agents.monitor:main",
        ],
    },
)
