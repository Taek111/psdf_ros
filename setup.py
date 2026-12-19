from setuptools import find_packages, setup


setup(
    name="psdf_ros",
    version="0.1.0",
    packages=find_packages("src"),
    package_dir={"": "src"},
    package_data={"psdf_ros.core": ["cuda/psdf.cu", "cuda/*.cuh", "acados/*.in"]},
    install_requires=[],
)
