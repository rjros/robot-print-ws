from setuptools import setup

package_name = "print_viz"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/print_viz.launch.py"]),
        ("share/" + package_name + "/rviz", ["rviz/print_viz.rviz"]),
        ("share/" + package_name + "/config", ["config/bench.yaml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ricardo",
    maintainer_email="you@example.com",
    description="Print-path contract visualisation",
    license="MIT",
    entry_points={
        "console_scripts": [
            "marker_node = print_viz.marker_node:main",
        ],
    },
)
