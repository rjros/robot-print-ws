from setuptools import setup

package_name = "print_plan"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/print_plan.launch.py", "launch/ik_check.launch.py"]),
        ("share/" + package_name + "/config", ["config/xarm6.yaml", "config/rv4frl.yaml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ricardo",
    maintainer_email="you@example.com",
    description="Reachability / planning check for print-path contracts",
    license="MIT",
    entry_points={"console_scripts": ["plan_node = print_plan.plan_node:main",
                                      "ik_check_node = print_plan.ik_check_node:main",
                                      "tip_trace_node = print_plan.tip_trace_node:main",
                                      "tip_compare = print_plan.tip_trace_node:compare"]},
)
