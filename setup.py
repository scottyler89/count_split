import setuptools

with open("README.md", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", encoding="utf-8") as fh:
    install_requires = [
        line.strip() for line in fh if line.strip() and not line.startswith("#")
    ]

setuptools.setup(
    name="count_split",
    version="1.0.0",
    author="Scott Tyler",
    author_email="scottyler89+bitbucket@gmail.com",
    description="Reproducible molecule-level count allocation",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://bitbucket.org/scottyler892/count_split",
    project_urls={
        "Changelog": "https://bitbucket.org/scottyler892/count_split/src/main/CHANGELOG.md",
        "Methodology": "https://anna-neufeld.github.io/countsplit/",
    },
    license="AGPL-3.0-only",
    license_files=("LICENSE",),
    packages=setuptools.find_packages(),
    install_requires=install_requires,
    python_requires=">=3.10",
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3 :: Only",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
    ],
)
