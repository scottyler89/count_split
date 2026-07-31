import setuptools

with open("README.md", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", encoding="utf-8") as fh:
    install_requires = [
        line.strip() for line in fh if line.strip() and not line.startswith("#")
    ]

setuptools.setup(
    name="count_split",
    version="1.0.1",
    author="Scott Tyler",
    author_email="scottyler89@gmail.com",
    description="Reproducible molecule-level count allocation",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/scottyler89/count_split",
    project_urls={
        "Changelog": "https://github.com/scottyler89/count_split/blob/main/CHANGELOG.md",
        "Source": "https://github.com/scottyler89/count_split",
        "Issues": "https://github.com/scottyler89/count_split/issues",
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
