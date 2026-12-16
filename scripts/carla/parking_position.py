import carla

town04_bound = {
    "x_min": 264.0,
    "x_max": 304.0,
    "y_min": -241.0,
    "y_max": -178.0,
}

parking_vehicle_locations_Town04 = [
    # row 1
    carla.Location(x=298.5, y=-235.73, z=0.3),  # 1-1
    carla.Location(x=298.5, y=-232.73, z=0.3),  # 1-2
    carla.Location(x=298.5, y=-229.53, z=0.3),  # 1-3
    carla.Location(x=298.5, y=-226.43, z=0.3),  # 1-4
    carla.Location(x=298.5, y=-223.43, z=0.3),  # 1-5
    carla.Location(x=298.5, y=-220.23, z=0.3),  # 1-6
    carla.Location(x=298.5, y=-217.23, z=0.3),  # 1-7
    carla.Location(x=298.5, y=-214.03, z=0.3),  # 1-8
    carla.Location(x=298.5, y=-210.73, z=0.3),  # 1-9
    carla.Location(x=298.5, y=-207.30, z=0.3),  # 1-10
    carla.Location(x=298.5, y=-204.23, z=0.3),  # 1-11
    carla.Location(x=298.5, y=-201.03, z=0.3),  # 1-12
    carla.Location(x=298.5, y=-198.03, z=0.3),  # 1-13
    carla.Location(x=298.5, y=-194.90, z=0.3),  # 1-14
    carla.Location(x=298.5, y=-191.53, z=0.3),  # 1-15
    carla.Location(x=298.5, y=-188.20, z=0.3),  # 1-16

    # row 2
    carla.Location(x=290.9, y=-235.73, z=0.3),  # 2-1
    carla.Location(x=290.9, y=-232.73, z=0.3),  # 2-2
    carla.Location(x=290.9, y=-229.53, z=0.3),  # 2-3
    carla.Location(x=290.9, y=-226.43, z=0.3),  # 2-4
    carla.Location(x=290.9, y=-223.43, z=0.3),  # 2-5
    carla.Location(x=290.9, y=-220.23, z=0.3),  # 2-6
    carla.Location(x=290.9, y=-217.23, z=0.3),  # 2-7
    carla.Location(x=290.9, y=-214.03, z=0.3),  # 2-8
    carla.Location(x=290.9, y=-210.73, z=0.3),  # 2-9
    carla.Location(x=290.9, y=-207.30, z=0.3),  # 2-10
    carla.Location(x=290.9, y=-204.23, z=0.3),  # 2-11
    carla.Location(x=290.9, y=-201.03, z=0.3),  # 2-12
    carla.Location(x=290.9, y=-198.03, z=0.3),  # 2-13
    carla.Location(x=290.9, y=-194.90, z=0.3),  # 2-14
    carla.Location(x=290.9, y=-191.53, z=0.3),  # 2-15
    carla.Location(x=290.9, y=-188.20, z=0.3),  # 2-16

    # row 3
    carla.Location(x=280.0, y=-235.73, z=0.3),  # 3-1
    carla.Location(x=280.0, y=-232.73, z=0.3),  # 3-2
    carla.Location(x=280.0, y=-229.53, z=0.3),  # 3-3
    carla.Location(x=280.0, y=-226.43, z=0.3),  # 3-4
    carla.Location(x=280.0, y=-223.43, z=0.3),  # 3-5
    carla.Location(x=280.0, y=-220.23, z=0.3),  # 3-6
    carla.Location(x=280.0, y=-217.23, z=0.3),  # 3-7
    carla.Location(x=280.0, y=-214.03, z=0.3),  # 3-8
    carla.Location(x=280.0, y=-210.73, z=0.3),  # 3-9
    carla.Location(x=280.0, y=-207.30, z=0.3),  # 3-10
    carla.Location(x=280.0, y=-204.23, z=0.3),  # 3-11
    carla.Location(x=280.0, y=-201.03, z=0.3),  # 3-12
    carla.Location(x=280.0, y=-198.03, z=0.3),  # 3-13
    carla.Location(x=280.0, y=-194.90, z=0.3),  # 3-14
    carla.Location(x=280.0, y=-191.53, z=0.3),  # 3-15
    carla.Location(x=280.0, y=-188.20, z=0.3),  # 3-16

    # row 4
    carla.Location(x=272.5, y=-235.73, z=0.3),  # 4-1
    carla.Location(x=272.5, y=-232.73, z=0.3),  # 4-2
    carla.Location(x=272.5, y=-229.53, z=0.3),  # 4-3
    carla.Location(x=272.5, y=-226.43, z=0.3),  # 4-4
    carla.Location(x=272.5, y=-223.43, z=0.3),  # 4-5
    carla.Location(x=272.5, y=-220.23, z=0.3),  # 4-6
    carla.Location(x=272.5, y=-217.23, z=0.3),  # 4-7
    carla.Location(x=272.5, y=-214.03, z=0.3),  # 4-8
    carla.Location(x=272.5, y=-210.73, z=0.3),  # 4-9
    carla.Location(x=272.5, y=-207.30, z=0.3),  # 4-10
    carla.Location(x=272.5, y=-204.23, z=0.3),  # 4-11
    carla.Location(x=272.5, y=-201.03, z=0.3),  # 4-12
    carla.Location(x=272.5, y=-198.03, z=0.3),  # 4-13
    carla.Location(x=272.5, y=-194.90, z=0.3),  # 4-14
    carla.Location(x=272.5, y=-191.53, z=0.3),  # 4-15
    carla.Location(x=272.5, y=-188.20, z=0.3),  # 4-16
]
