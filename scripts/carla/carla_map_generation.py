#!/usr/bin/env python3
import random
import rospy
import carla
from parking_position import (
    parking_vehicle_locations_Town04,
    town04_bound,
)


def valid_vehicle(bp: carla.ActorBlueprint) -> bool:
    """Select four-wheel vehicles, excluding buses and fire trucks."""
    try:
        if int(bp.get_attribute('number_of_wheels')) != 4:
            return False
        bid = bp.id.lower()
        exclude_keywords = (
            'bus',
            'coach',
            'volkswagen.t2',
            'firetruck',
            'fire_truck',
            'fire-truck',
        )
        if any(k in bid for k in exclude_keywords):
            return False
        return True
    except Exception:
        return False


def spawn_static_vehicles(world: carla.World, num_random_vehicles: int) -> list:
    blueprint_library = world.get_blueprint_library()
    vehicle_bps = [bp for bp in blueprint_library.filter('vehicle') if valid_vehicle(bp)]
    if not vehicle_bps:
        raise RuntimeError('No valid 4-wheel vehicle blueprints found')

    positions = parking_vehicle_locations_Town04
    num_to_spawn = min(num_random_vehicles, len(positions))
    chosen_positions = random.sample(positions, k=num_to_spawn)

    yaw_candidates = [0.0, 180.0]
    spawned = []
    for pos in chosen_positions:
        rot = carla.Rotation(yaw=random.choice(yaw_candidates))
        transform = carla.Transform(pos, rot)
        bp = random.choice(vehicle_bps)
        npc = world.try_spawn_actor(bp, transform)
        if npc is not None:
            try:
                npc.set_simulate_physics(False)
            except Exception:
                pass
            spawned.append(npc)
    return spawned


def get_small_vehicle_blueprints(blueprint_library: carla.BlueprintLibrary) -> list:
    """Prefer small vehicles, falling back to all valid four-wheel vehicles."""
    vehicle_bps = [bp for bp in blueprint_library.filter('vehicle') if valid_vehicle(bp)]
    if not vehicle_bps:
        return []

    exclude_keywords = (
        'pickup',
        'van',
        'suv',
        'truck',
        'ambulance',
    )
    small_bps = [bp for bp in vehicle_bps if not any(k in bp.id.lower() for k in exclude_keywords)]
    return small_bps if small_bps else vehicle_bps


def spawn_fixed_small_vehicles(world: carla.World, transforms: list) -> list:
    """Spawn small static vehicles at the given transforms (as obstacles)."""
    blueprint_library = world.get_blueprint_library()
    vehicle_bps = get_small_vehicle_blueprints(blueprint_library)
    if not vehicle_bps:
        raise RuntimeError('No suitable vehicle blueprints found for fixed obstacles')

    spawned = []
    for tf in transforms:
        bp = random.choice(vehicle_bps)
        npc = world.try_spawn_actor(bp, tf)
        if npc is not None:
            try:
                npc.set_simulate_physics(False)
            except Exception:
                rospy.logwarn("Failed to disable physics for actor %s", npc.id)
            spawned.append(npc)
    return spawned


def destroy_actors(actors: list) -> None:
    for actor in actors:
        try:
            actor.destroy()
        except Exception:
            pass


def set_bird_eye_view(world: carla.World, center: carla.Location = None, height: float = 60.0) -> None:
    """Place the spectator above center, defaulting to the Town04 parking lot."""
    try:
        spectator = world.get_spectator()
        if center is None:
            cx = 0.5 * (town04_bound["x_min"] + town04_bound["x_max"])
            cy = 0.5 * (town04_bound["y_min"] + town04_bound["y_max"])
            center = carla.Location(x=cx, y=cy, z=height)
        else:
            center = carla.Location(x=center.x, y=center.y, z=height)
        spectator.set_transform(carla.Transform(center, carla.Rotation(pitch=-90.0, yaw=0.0, roll=0.0)))
    except Exception:
        pass


def run():
    host = rospy.get_param('~host', '127.0.0.1')
    port = int(rospy.get_param('~port', 2000))
    num_random_vehicles = int(rospy.get_param('~num_random_vehicles', 16))
    seed = int(rospy.get_param('~seed', 0))
    timeout = float(rospy.get_param('~timeout', 5.0))
    unload_parked_layer = bool(rospy.get_param('~unload_parked_layer', True))
    exit_after_spawn = bool(rospy.get_param('~exit_after_spawn', False))
    world_ready_timeout = float(rospy.get_param('~world_ready_timeout', 30.0))
    bridge_service_timeout = float(rospy.get_param('~bridge_service_timeout', 60.0))
    expected_town = rospy.get_param('~expected_town', '')

    random.seed(seed)

    client = carla.Client(host, port)
    client.set_timeout(timeout)
    # Wait for the bridge to initialize the world.
    try:
        rospy.loginfo('Waiting for CARLA bridge service /carla/get_blueprints (timeout=%.1fs)...', bridge_service_timeout)
        rospy.wait_for_service('/carla/get_blueprints', timeout=bridge_service_timeout)
    except Exception:
        rospy.logwarn('Bridge service /carla/get_blueprints not available within timeout; proceeding anyway.')

    rospy.loginfo('Using existing CARLA world from carla_ros_bridge (no map load).')
    world = client.get_world()
    deadline = rospy.Time.now().to_sec() + world_ready_timeout
    while not rospy.is_shutdown():
        try:
            cur_map = world.get_map()
            if cur_map is not None:
                if expected_town:
                    name = cur_map.name
                    if name == expected_town:
                        break
                else:
                    break
        except Exception:
            pass
        if rospy.Time.now().to_sec() >= deadline:
            rospy.logwarn('Timeout waiting for CARLA world/map (expected_town=%s); proceeding anyway.', expected_town if expected_town else '(none)')
            break
        rospy.sleep(0.2)

    if unload_parked_layer:
        try:
            world.unload_map_layer(carla.MapLayer.ParkedVehicles)
        except Exception:
            rospy.logwarn('Failed to unload parked vehicles layer')

    actors = []
    # Fixed scenario obstacles in CARLA coordinates; yaw is in degrees.
    fixed_transforms = [
        carla.Transform(
            carla.Location(x=288.258, y=-231.371, z=0.3),
            carla.Rotation(pitch=0.0, yaw=-74.801, roll=0.0),
        ),
        carla.Transform(
            carla.Location(x=283.808, y=-221.455, z=0.3),
            carla.Rotation(pitch=0.0, yaw=-95.871, roll=0.0),
        ),
    ]
    fixed_small = spawn_fixed_small_vehicles(world, fixed_transforms)
    actors.extend(fixed_small)
    rospy.loginfo('Spawned fixed small static vehicles=%d', len(fixed_small))

    # Sample parked vehicles from the predefined slots.
    npcs = spawn_static_vehicles(world, num_random_vehicles)
    actors.extend(npcs)

    rospy.loginfo('Spawned random static vehicles=%d', len(npcs))

    set_bird_eye_view(world)

    if exit_after_spawn:
        rospy.loginfo('exit_after_spawn=true: leaving spawned actors in the CARLA world.')
        return

    def _shutdown():
        rospy.loginfo('Shutting down. Destroying %d actors...', len(actors))
        destroy_actors(actors)
    rospy.on_shutdown(_shutdown)

    rospy.spin()


if __name__ == '__main__':
    rospy.init_node('carla_map_generation')
    try:
        run()
    except Exception as e:
        rospy.logerr('Fatal error: %s', str(e))
        raise
