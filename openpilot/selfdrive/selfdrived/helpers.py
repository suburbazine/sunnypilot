import math
from enum import StrEnum, auto

from openpilot.cereal import messaging
from opendbc.car.structs import car
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.locationd.helpers import Pose
from opendbc.car import ACCELERATION_DUE_TO_GRAVITY
from opendbc.car.lateral import ISO_LATERAL_ACCEL
from opendbc.car.interfaces import ACCEL_MIN, ACCEL_MAX

MIN_EXCESSIVE_ACTUATION_COUNT = int(0.25 / DT_CTRL)
MIN_LATERAL_ENGAGE_BUFFER = int(1 / DT_CTRL)
_ACCEL_MAX_2 = ACCEL_MAX * 2
_ACCEL_MIN_2 = ACCEL_MIN * 2
_ISO_LATERAL_ACCEL_2 = ISO_LATERAL_ACCEL * 2


class ExcessiveActuationType(StrEnum):
  LONGITUDINAL = auto()
  LATERAL = auto()


class ExcessiveActuationCheck:
  __slots__ = ('_excessive_counter', '_engaged_counter', '_last_pose', '_last_accel_x', '_last_yaw_rate', '_last_vp_rf', '_last_roll_sin_g')

  def __init__(self):
    self._excessive_counter = 0
    self._engaged_counter = 0
    self._last_pose: Pose | None = None
    self._last_accel_x = 0.0
    self._last_yaw_rate = 0.0
    self._last_vp_rf = -1
    self._last_roll_sin_g = 0.0

  def update_calibrated(self, car_control, CS: car.CarState, accel_calibrated: float, yaw_rate: float, roll_sin_g: float,
                        steering_pressed: bool | None = None, v_ego: float | None = None) -> ExcessiveActuationType | None:
    # CS.aEgo can be noisy to bumps in the road, transitioning from standstill, losing traction, etc.
    # longitudinal
    excessive_long_actuation = (accel_calibrated > _ACCEL_MAX_2 or accel_calibrated < _ACCEL_MIN_2) and car_control.longActive

    # lateral: prevent false positives after overriding
    excessive_lat_actuation = False
    if car_control.latActive and not (CS.steeringPressed if steering_pressed is None else steering_pressed):
      self._engaged_counter += 1
      if self._engaged_counter > MIN_LATERAL_ENGAGE_BUFFER:
        vel = CS.vEgo if v_ego is None else v_ego
        if abs((vel * yaw_rate) - roll_sin_g) > _ISO_LATERAL_ACCEL_2:
          excessive_lat_actuation = True
    else:
      self._engaged_counter = 0

    # deviceMotion acceleration can be noisy due to bad mounting or aliased deviceMotion measurements
    if (excessive_long_actuation or excessive_lat_actuation) and abs(CS.aEgo - accel_calibrated) < 2:
      self._excessive_counter += 1
      if self._excessive_counter > MIN_EXCESSIVE_ACTUATION_COUNT:
        return ExcessiveActuationType.LONGITUDINAL if excessive_long_actuation else ExcessiveActuationType.LATERAL
    else:
      self._excessive_counter = 0

    return None

  def update(self, sm: messaging.SubMaster, CS: car.CarState, calibrated_pose: Pose) -> ExcessiveActuationType | None:
    if calibrated_pose is not self._last_pose:
      self._last_pose = calibrated_pose
      self._last_accel_x = float(calibrated_pose.acceleration.x)
      self._last_yaw_rate = float(calibrated_pose.angular_velocity.yaw)

    if hasattr(sm, 'recv_frame'):
      rf = sm.recv_frame['vehicleParameters']
      if rf != self._last_vp_rf:
        self._last_vp_rf = rf
        self._last_roll_sin_g = math.sin(sm['vehicleParameters'].roll) * ACCELERATION_DUE_TO_GRAVITY
      roll_sin_g = self._last_roll_sin_g
    else:
      roll_sin_g = math.sin(sm['vehicleParameters'].roll) * ACCELERATION_DUE_TO_GRAVITY

    return self.update_calibrated(sm['carControl'], CS, self._last_accel_x, self._last_yaw_rate, roll_sin_g)
