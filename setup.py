"""Install the companion code of the book:

    pip install -e .          (run in this folder, e.g. from the Anaconda Prompt)
"""
from setuptools import setup, find_packages

setup(
    name="pysitechar",
    version="0.1.0",
    description="Probabilistic site characterisation with limited data - companion code",
    packages=find_packages(include=["pysitechar", "pysitechar.*"]),
    package_data={"pysitechar": ["data/*.csv"]},
    python_requires=">=3.8",
    install_requires=["numpy", "scipy", "pandas", "matplotlib"],
)
