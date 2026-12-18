from setuptools import setup, find_packages

setup(
    name="hrl",
    version="0.1.0",
    author="Mustafa Okan Araz",
    description="VALP and VALP-WM on PushT",
    packages=find_packages(include=["hrl", "hrl.*"]),
    python_requires=">=3.10",
)
