from setuptools import setup, find_packages

setup(
    name="hrl",
    version="0.1.0",
    author="M. Okan Araz",
    description="VALP on the ant maze tasks",
    packages=find_packages(include=["hrl", "hrl.*"]),
    # The ant model, read by `hrl/envs/maze_env.py` when an env is built.
    package_data={"hrl.envs": ["assets/*.xml"]},
    python_requires=">=3.10",
)
