from setuptools import setup, find_packages

setup(
    name="control-intelligence",
    version="0.1.0",
    author="AI7 Private Limited",
    description="RL-based joint Cooling+Power+Networking controller for data centers",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.1.0",
        "gymnasium>=0.29.0",
        "numpy>=1.24.0",
        "scipy>=1.11.0",
        "scikit-learn>=1.3.0",
        "pyyaml>=6.0.1",
        "tensorboard>=2.14.0",
        "matplotlib>=3.7.0",
        "pandas>=2.0.0",
    ],
    extras_require={
        "dev": ["pytest>=7.4.0", "pytest-cov>=4.1.0", "jupyter>=1.0.0"],
        "wandb": ["wandb>=0.16.0"],
    },
    entry_points={
        "console_scripts": [
            "ci-train=datacenter_ci.training.train:main",
        ],
    },
)
