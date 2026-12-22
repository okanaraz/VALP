from setuptools import setup, find_packages

setup(
    name="hrl",
    version="0.1.0",
    author="M. Okan Araz",
    description="VALP on the car-parking task",
    packages=find_packages(include=["hrl", "hrl.*"]),
    python_requires=">=3.10",
)
