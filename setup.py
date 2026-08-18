from setuptools import find_packages, setup

setup(
    name="diffusion-super-resolution",
    version="0.1.0",
    description="Latent diffusion 4x super-resolution with LoRA domain adaptation and DPM++ 2M Karras fast sampling, built from scratch.",
    packages=find_packages(include=["src", "src.*"]),
    python_requires=">=3.10",
    install_requires=["torch>=2.1", "numpy>=1.24", "scipy>=1.10", "pyyaml>=6.0", "pillow>=10.0"],
)
