import json
import math
import platform

import openpilot.cereal.messaging as messaging
from openpilot.cereal import custom
from openpilot.common.gps import get_gps_location_service
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD
from openpilot.sunnypilot.navd.helpers import Coordinate
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control import MIN_V

MapState = VisionState = custom.LongitudinalPlanSP.SmartCruiseControl.MapState

ACTIVE_STATES = (MapState.turning, )
ENABLED_STATES = (MapState.enabled, MapState.overriding, *ACTIVE_STATES)

R = 6373000.0  # approximate radius of earth in meters
TO_RADIANS = math.pi / 180
TO_DEGREES = 180 / math.pi
TARGET_JERK = -0.6  # m/s^3 There's some jounce limits that are not consistent so we're fudging this some
TARGET_ACCEL = -1.2  # m/s^2 should match up with the long planner limit
TARGET_OFFSET = 1.0  # seconds - This controls how soon before the curve you reach the target velocity. It also helps
                     # reach the target velocity when inaccuracies in the distance modeling logic would cause overshoot.
                     # The value is multiplied against the target velocity to determine the additional distance. This is
                     # done to keep the distance calculations consistent but results in the offset actually being less
                     # time than specified depending on how much of a speed differential there is between v_ego and the
                     # target velocity.


def velocities_from_param(param: str, params: Params):
  if params is None:
    params = Params()

  json_str = params.get(param)
  if json_str is None:
    return None

  velocities = json.loads(json_str)

  return velocities


def calculate_accel(t, target_jerk, a_ego):
  return a_ego + target_jerk * t


def calculate_velocity(t, target_jerk, a_ego, v_ego):
  return v_ego + a_ego * t + target_jerk/2 * (t ** 2)


def calculate_distance(t, target_jerk, a_ego, v_ego):
  return t * v_ego + a_ego/2 * (t ** 2) + target_jerk/6 * (t ** 3)


# points should be in radians
# output is meters
def distance_to_point(ax, ay, bx, by):
  sdx = math.sin((bx - ax) * 0.5)
  sdy = math.sin((by - ay) * 0.5)
  a = sdx * sdx + math.cos(ax) * math.cos(bx) * sdy * sdy
  c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))

  return R * c  # in meters


_PARAMS_UPDATE_FRAMES = int(PARAMS_UPDATE_PERIOD / DT_MDL)


class SmartCruiseControlMap:
  v_target: float = 0
  a_target: float = 0.
  v_ego: float = 0.
  a_ego: float = 0.
  output_v_target: float = V_CRUISE_UNSET
  output_a_target: float = 0.

  def __init__(self):
    self.params = Params()
    self.mem_params = Params("/dev/shm/params") if platform.system() != "Darwin" else self.params
    self.enabled = self.params.get_bool("SmartCruiseControlMap")
    self.long_enabled = False
    self.long_override = False
    self.is_enabled = False
    self.is_active = False
    self.state = MapState.disabled
    self.v_cruise = 0
    self.target_lat = 0.0
    self.target_lon = 0.0
    self.frame = -1

    self.gps_location_service = get_gps_location_service(self.params)
    self.last_position = Coordinate(0.0, 0.0)
    self._last_vel_json: str | bytes | None = None
    self.target_velocities = velocities_from_param("MapTargetVelocities", self.mem_params) or []

  def get_v_target_from_control(self) -> float:
    if self.is_active:
      return max(self.v_target, MIN_V)

    return V_CRUISE_UNSET

  def get_a_target_from_control(self) -> float:
    return self.a_ego

  def update_params(self):
    if self.frame % _PARAMS_UPDATE_FRAMES == 0:
      self.enabled = self.params.get_bool("SmartCruiseControlMap")

  def update_calculations(self, sm: messaging.SubMaster) -> None:
    gps = sm[self.gps_location_service]
    self.last_position = Coordinate(gps.latitude, gps.longitude)
    lat = self.last_position.latitude
    lon = self.last_position.longitude

    raw_json = self.mem_params.get("MapTargetVelocities")
    if raw_json != self._last_vel_json:
      self._last_vel_json = raw_json
      self.target_velocities = json.loads(raw_json) if raw_json is not None else []
      if not self.target_velocities:
        self.target_velocities = []

    if self.last_position is None or not self.target_velocities:
      if self.last_position is not None:
        self.v_target = 100.0
        self.target_lat = 0.0
        self.target_lon = 0.0
      return

    min_dist = 1000
    min_idx = 0
    distances = []
    lat_rad = lat * TO_RADIANS
    lon_rad = lon * TO_RADIANS
    cos_lat = math.cos(lat_rad)

    # find our location in the path
    for i, target_velocity in enumerate(self.target_velocities):
      tlat_rad = target_velocity["latitude"] * TO_RADIANS
      tlon_rad = target_velocity["longitude"] * TO_RADIANS
      sdx = math.sin((tlat_rad - lat_rad) * 0.5)
      sdy = math.sin((tlon_rad - lon_rad) * 0.5)
      ha = sdx * sdx + cos_lat * math.cos(tlat_rad) * sdy * sdy
      d = R * (2.0 * math.atan2(math.sqrt(ha), math.sqrt(1.0 - ha)))
      distances.append(d)
      if d < min_dist:
        min_dist = d
        min_idx = i

    # only look at values from our current position forward
    forward_points = self.target_velocities[min_idx:]
    forward_distances = distances[min_idx:]

    # Hoist loop-invariant deceleration kinematics
    v_ego = self.v_ego
    a_ego = self.a_ego
    a_diff = a_ego - TARGET_ACCEL
    accel_t = abs(a_diff / TARGET_JERK)
    min_accel_v = calculate_velocity(accel_t, TARGET_JERK, a_ego, v_ego)
    base_accel_d = calculate_distance(accel_t, TARGET_JERK, a_ego, v_ego)
    quad_a = 0.5 * TARGET_JERK
    two_a = 2.0 * quad_a
    b_sq = a_ego * a_ego

    # find velocities that we are within the distance we need to adjust for
    valid_velocities = []
    for i, target_velocity in enumerate(forward_points):
      tv = target_velocity["velocity"]
      if tv > v_ego:
        continue

      d = forward_distances[i]

      if tv > min_accel_v:
        # calculate time needed based on target jerk
        c = v_ego - tv
        disc = b_sq - 4.0 * quad_a * c
        if disc < 0.0:
          continue
        sqrt_disc = math.sqrt(disc)
        t_a = -1.0 * (sqrt_disc + a_ego) / two_a
        t = t_a if t_a > 0.0 else (sqrt_disc - a_ego) / two_a
        max_d = calculate_distance(t, TARGET_JERK, a_ego, v_ego)
      else:
        t = abs((min_accel_v - tv) / TARGET_ACCEL)
        max_d = base_accel_d + calculate_distance(t, 0, TARGET_ACCEL, min_accel_v)

      if d < max_d + tv * TARGET_OFFSET:
        valid_velocities.append((float(tv), target_velocity["latitude"], target_velocity["longitude"]))

    # Find the smallest velocity we need to adjust for
    min_v = 100.0
    target_lat = 0.0
    target_lon = 0.0
    for tv, lat, lon in valid_velocities:
      if tv < min_v:
        min_v = tv
        target_lat = lat
        target_lon = lon

    if self.v_target < min_v and not (self.target_lat == 0 and self.target_lon == 0):
      for target_velocity in forward_points:
        tv = target_velocity["velocity"]
        if tv > v_ego:
          continue

        if target_velocity["latitude"] == self.target_lat and target_velocity["longitude"] == self.target_lon and tv == self.v_target:
          return

      # not found so let's reset
      self.v_target = 0.0
      self.target_lat = 0.0
      self.target_lon = 0.0

    self.v_target = min_v
    self.target_lat = target_lat
    self.target_lon = target_lon

  def _update_state_machine(self) -> tuple[bool, bool]:
    # ENABLED, TURNING
    if self.state != MapState.disabled:
      if not self.long_enabled or not self.enabled:
        self.state = MapState.disabled
      elif self.long_override:
        self.state = MapState.overriding

      else:
        # ENABLED
        if self.state == MapState.enabled:
          if self.v_cruise > self.v_target != 0:
            self.state = MapState.turning

        # TURNING
        elif self.state == MapState.turning:
          if self.v_cruise <= self.v_target or self.v_target == 0:
            self.state = MapState.enabled

        # OVERRIDING
        elif self.state == MapState.overriding:
          if not self.long_override:
            if self.v_cruise > self.v_target != 0:
              self.state = MapState.turning
            else:
              self.state = MapState.enabled

    # DISABLED
    elif self.state == MapState.disabled:
      if self.long_enabled and self.enabled:
        if self.long_override:
          self.state = MapState.overriding
        else:
          self.state = MapState.enabled

    enabled = self.state in ENABLED_STATES
    active = self.state in ACTIVE_STATES

    return enabled, active

  def update(self, sm: messaging.SubMaster, long_enabled: bool, long_override: bool, v_ego, a_ego, v_cruise) -> None:
    self.long_enabled = long_enabled
    self.long_override = long_override
    self.v_ego = v_ego
    self.a_ego = a_ego
    self.v_cruise = v_cruise

    self.update_params()
    if self.enabled and self.long_enabled:
      self.update_calculations(sm)

    self.is_enabled, self.is_active = self._update_state_machine()

    self.output_v_target = self.get_v_target_from_control()
    self.output_a_target = self.get_a_target_from_control()

    self.frame += 1
