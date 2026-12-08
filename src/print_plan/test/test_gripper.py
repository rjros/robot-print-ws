from print_plan.gripper import gripper_is_closed


def test_gripper_is_closed():
    assert gripper_is_closed({"drive_joint": 0.85}, "drive_joint", 0.85, 0.05)
    assert gripper_is_closed({"drive_joint": 0.82}, "drive_joint", 0.85, 0.05)
    assert not gripper_is_closed({"drive_joint": 0.0}, "drive_joint", 0.85, 0.05)
    assert not gripper_is_closed({"joint1": 0.0}, "drive_joint", 0.85, 0.05)
