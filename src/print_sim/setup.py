from setuptools import setup

package_name = "print_sim"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/sim.launch.py", "launch/servo.launch.py", "launch/rv4frl_sim.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={"console_scripts": ["mocap_sim = print_sim.mocap_sim:main", "table_slide = print_sim.table_slide:main",
                                         "servo_node = print_sim.servo_node:main"]},
)
