"""
Setup configuration for the data poisoning attacks package.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="data-poisoning-attacks",
    version="1.0.0",
    author="Sheillah Khaluvitsi",
    author_email="your.email@example.com",
    description="Implementation and analysis of data poisoning attacks on classical ML models",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/shishi177-cpu/data-poisoning-attacks",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
    python_requires=">=3.7",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=3.0.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
            "pylint>=2.12.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "run-example=example:main",
        ],
    },
)
