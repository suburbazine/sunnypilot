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
MIN_ENGAGE_BUFFER = int(1 / DT_CTRL)
_ACCEL_MAX_2 = ACCEL_MAX * 2
_ACCEL_MIN_2 = ACCEL_MIN * 2
_ISO_LATERAL_ACCEL_2 = ISO_LATERAL_ACCEL * 2


class ExcessiveActuationType(StrEnum):
  LONGITUDINAL = auto()
  LATERAL = auto()


class ExcessiveActuationCheck:
  __slots__ = (
    '_excessive_counter', '_long_engaged_counter', '_lat_engaged_counter',
    '_last_pose', '_last_accel_x', '_last_yaw_rate', '_last_vp_rf', '_last_roll_sin_g', '_last_vp_valid',
  )

  def __init__(self):
    self._excessive_counter = 0
    self._long_engaged_counter = 0
    self._lat_engaged_counter = 0
    self._last_pose: Pose | None = None
    self._last_accel_x = 0.0
    self._last_yaw_rate = 0.0
    self._last_vp_rf = -1
    self._last_roll_sin_g = 0.0
    self._last_vp_valid = False

  def update_calibrated(self, car_control, CS: car.CarState, accel_calibrated: float, yaw_rate: float, roll_sin_g: float,
                        vp_valid: bool = True, controls_curvature: float = 0.0,
                        steering_pressed: bool | None = None, v_ego: float | None = None) -> ExcessiveActuationType | None:
    # CS.aEgo can be noisy to bumps in the road, transitioning from standstill, losing traction, etc.
    # longitudinal
    self._long_engaged_counter = self._long_engaged_counter + 1 if car_control.longActive else 0
    excessive_long_actuation = (
      self._long_engaged_counter > MIN_ENGAGE_BUFFER and
      (accel_calibrated > _ACCEL_MAX_2 or accel_calibrated < _ACCEL_MIN_2)
    )

    # lateral: prevent false positives after overriding or loose mount
    excessive_lat_actuation = False
    if car_control.latActive and not (CS.steeringPressed if steering_pressed is None else steering_pressed) and vp_valid:
      self._lat_engaged_counter += 1
      if self._lat_engaged_counter > MIN_ENGAGE_BUFFER:
        vel = CS.vEgo if v_ego is None else v_ego
        roll_compensated_lateral_accel = (vel * yaw_rate) - roll_sin_g
        if abs(roll_compensated_lateral_accel) > _ISO_LATERAL_ACCEL_2:
          steering_lateral_accel = (vel * vel * controls_curvature) - roll_sin_g
          if roll_compensated_lateral_accel * steering_lateral_accel > 0 and abs(steering_lateral_accel) > ISO_LATERAL_ACCEL:
            excessive_lat_actuation = True
    else:
      self._lat_engaged_counter = 0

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
        vp = sm['vehicleParameters']
        self._last_roll_sin_g = math.sin(vp.roll) * ACCELERATION_DUE_TO_GRAVITY
        self._last_vp_valid = bool(vp.valid)
      roll_sin_g = self._last_roll_sin_g
      vp_valid = self._last_vp_valid
    else:
      vp = sm['vehicleParameters']
      roll_sin_g = math.sin(vp.roll) * ACCELERATION_DUE_TO_GRAVITY
      vp_valid = bool(vp.valid)

    return self.update_calibrated(
      sm['carControl'], CS, self._last_accel_x, self._last_yaw_rate, roll_sin_g,
      vp_valid=vp_valid, controls_curvature=sm['controlsState'].curvature,
    )
