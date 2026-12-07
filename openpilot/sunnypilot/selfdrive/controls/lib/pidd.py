"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import math
from collections import deque

from opendbc.car.interfaces import get_torque_params
from opendbc.car.vehicle_model import VehicleModel
from openpilot.cereal import log
from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY
from openpilot.common.fast_math import clip, interp
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.pid import PIDController
from openpilot.selfdrive.controls.lib.latcontrol import LatControl

# gains are in lateral acceleration, scaled to torque per degree by each car's vehicle model and latAccelFactor
PIDD_VERSION = 2.0
INTERP_SPEEDS = [1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 30.0]
KP_INTERP = [250.0, 120.0, 65.0, 30.0, 11.5, 5.5, 3.5, 2.0, 0.8]
TD_INTERP = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.15, 0.2]
HIGH_SPEED_BP = [25.0, 29.0]
TURN_RATE_BP = [5.0, 20.0]
TURN_LAT_ACCEL_BP = [0.18, 0.53]
DESIRED_ANGLE_BUFFER_SECONDS = 1.0
LIVE_LAT_ACCEL_FACTOR_RANGE = [1.0, 2.0]
LIVE_FRICTION_RANGE = [0.5, 2.0]
SWING_CAP_FRICTION = 1.3

_ZERO_ONE = (0.0, 1.0)
_KP_SPEED_BP = (12.0, 18.0)
_ROLL_LOAD_BP = (0.35, 0.7)
_SWING_BP = (16.0, 30.0)
_SWING_SPEED_BP = (3.0, 5.0, 10.0, 14.0)
_SWING_SPEED_V = (0.0, 1.0, 1.0, 0.0)
_SWING_ERR_BP = (3.0, 6.0)
_FRICTION_SCALE_V = (0.6, 1.0)
_ERR_FILTER_HZ_V = (1.0, 3.0)


def pidd_selected(CP):
  return CP.steerControlType == 'torque' and CP.lateralTuning.which() == 'pid' and len(CP.lateralTuning.pid.kpBP) == 0 and \
    CP.carFingerprint in get_torque_params()


def filter_rc(hz):
  return 1 / (2 * math.pi * hz)


def lat_accel_per_deg(VM, v_ego):
  return VM.calc_curvature(math.radians(1.0), v_ego, 0.0) * v_ego**2


class LatControlPidd(LatControl):
  def __init__(self, CP, CP_SP, CI, dt):
    super().__init__(CP, CP_SP, CI, dt)

    torque_params = get_torque_params()[CP.carFingerprint]
    self.VM = VehicleModel(CP)
    self.pid = PIDController(0.0, 0.0, 0.0, pos_limit=self.steer_max, neg_limit=-self.steer_max)
    self.offline_lat_accel_factor, self.offline_friction = float(torque_params['LAT_ACCEL_FACTOR']), float(torque_params['FRICTION'])
    self.lat_accel_factor = self.friction = None
    self.update_torque_parameters(self.offline_lat_accel_factor, 0.0, self.offline_friction)

    self.error_filter = FirstOrderFilter(0.0, filter_rc(1.0), dt)
    self.request_filter = FirstOrderFilter(0.0, filter_rc(3.0), dt, initialized=False)
    self.error_rate_filter = FirstOrderFilter(0.0, 0.0354, dt)
    self.wheel_angle_filter = FirstOrderFilter(0.0, filter_rc(10.0), dt, initialized=False)
    self.wheel_rate_filter = FirstOrderFilter(0.0, 0.005, dt)
    self.request_rate_ref = FirstOrderFilter(0.0, filter_rc(1.0), dt)
    self.break_rate = FirstOrderFilter(0.0, filter_rc(0.5), dt)
    self.break_rate2 = FirstOrderFilter(0.0, filter_rc(0.5), dt)
    self.break_error = FirstOrderFilter(0.0, filter_rc(1.0), dt)
    self.command_slow = FirstOrderFilter(0.0, filter_rc(0.5), dt, initialized=False)
    self.last_error = 0.0
    self.wheel_angle_held = None
    self.swing = 0.0

    buffer_len = int(DESIRED_ANGLE_BUFFER_SECONDS / dt)
    self.desired_angle_buffer = deque([0.0] * buffer_len, maxlen=buffer_len)
    self.delay_frames = int(clip(CP.steerActuatorDelay / dt + 1, 1, buffer_len))
    self.rate_span_frames = max(1, int(0.1 / dt))

  def update_torque_parameters(self, latAccelFactor, latAccelOffset, friction):
    # a learned factor below the offline one would raise every gain
    latAccelFactor = float(clip(
      latAccelFactor,
      LIVE_LAT_ACCEL_FACTOR_RANGE[0] * self.offline_lat_accel_factor,
      LIVE_LAT_ACCEL_FACTOR_RANGE[1] * self.offline_lat_accel_factor,
    ))
    friction = float(clip(
      friction,
      LIVE_FRICTION_RANGE[0] * self.offline_friction,
      LIVE_FRICTION_RANGE[1] * self.offline_friction,
    ))
    if (latAccelFactor, friction) == (self.lat_accel_factor, self.friction):
      return
    self.lat_accel_factor, self.friction = latAccelFactor, friction
    self.kp = [kp * lat_accel_per_deg(self.VM, v) / latAccelFactor for kp, v in zip(KP_INTERP, INTERP_SPEEDS, strict=True)]
    self.pid.set_gains(
      (INTERP_SPEEDS, self.kp),
      (INTERP_SPEEDS, [kp / 6.0 for kp in self.kp]),
      (INTERP_SPEEDS, [kp * td for kp, td in zip(self.kp, TD_INTERP, strict=True)]),
    )

  def reset(self):
    super().reset()
    self.pid.reset()
    self.swing = self.last_error = 0.0
    self.command_slow.initialized = False
    for f in (self.error_filter, self.error_rate_filter, self.wheel_rate_filter, self.request_rate_ref, self.break_error, self.break_rate, self.break_rate2):
      f.x = 0.0

  def update(self, active, CS, VM, params, steer_limited_by_safety, desired_curvature, calibrated_pose, curvature_limited, lat_delay,
             measured_curvature=None, pid_log=None):
    if pid_log is None:
      pid_log = log.ControlsState.LateralPIDState.new_message()
    steering_angle_deg = float(CS.steeringAngleDeg)
    v_ego = float(CS.vEgo)
    steering_pressed = bool(CS.steeringPressed)
    pid_log.steeringAngleDeg = steering_angle_deg
    pid_log.steeringRateDeg = float(CS.steeringRateDeg)

    high_speed = interp(v_ego, HIGH_SPEED_BP, _ZERO_ONE)
    angle_steers_des_no_offset = self.request_filter.update(math.degrees(VM.get_steer_from_curvature(-desired_curvature, v_ego, params.roll)))
    angle_steers_des = angle_steers_des_no_offset + params.angleOffsetDeg

    self.desired_angle_buffer.append(angle_steers_des)
    expected_angle = self.desired_angle_buffer[-self.delay_frames]
    request_rate = (self.desired_angle_buffer[-1] - self.desired_angle_buffer[-1 - self.rate_span_frames]) / (self.rate_span_frames * self.dt)
    request_rate_ref = self.request_rate_ref.update(request_rate)
    break_rate = self.break_rate2.update(self.break_rate.update(request_rate))
    # a 1 Hz error filter lags enough for P to pump a 2 Hz wheel swing, so it opens up only while the request turns the wheel
    error_filter_hz = interp(abs(request_rate_ref), TURN_RATE_BP, _ERR_FILTER_HZ_V)
    self.error_filter.update_alpha(filter_rc(interp(v_ego, HIGH_SPEED_BP, (error_filter_hz, 1.0))))
    error = self.error_filter.update(expected_angle - steering_angle_deg)
    # at highway speed, ignore the angle sensor toggling one count
    held = self.wheel_angle_held if self.wheel_angle_held is not None else steering_angle_deg
    wheel_backlash = 0.08 * high_speed
    self.wheel_angle_held = held = steering_angle_deg - clip(steering_angle_deg - held, -wheel_backlash, wheel_backlash)
    wheel_angle_last = self.wheel_angle_filter.x if self.wheel_angle_filter.initialized else held
    wheel_rate = self.wheel_rate_filter.update((self.wheel_angle_filter.update(held) - wheel_angle_last) / self.dt)

    wheel_swing = 0.0 if steering_pressed else min(abs(wheel_rate - request_rate_ref), 60.0)
    self.swing = max(wheel_swing, self.swing * (1.0 - self.dt))

    pid_log.steeringAngleDesiredDeg = float(angle_steers_des)
    pid_log.angleError = float(error)

    if not active:
      output_torque = 0.0
      if pid_log.active:
        pid_log.active = False
        pid_log.p = 0.0
        pid_log.i = 0.0
        pid_log.f = 0.0
        pid_log.output = 0.0
        pid_log.saturated = False
      else:
        pid_log.active = False
      self.reset()
    else:
      error_rate = self.error_rate_filter.update((error - self.last_error) / self.dt)
      self.last_error = error
      error_rate += high_speed * (-wheel_rate - error_rate)
      ff = angle_steers_des_no_offset * lat_accel_per_deg(VM, v_ego) / self.lat_accel_factor
      ff += 0.4 * params.roll * ACCELERATION_DUE_TO_GRAVITY / self.lat_accel_factor

      # break rack friction as soon as the request moves, before the error builds up
      error_deadzone = error - clip(error, -0.3, 0.3)
      turn_lat_accel = abs(desired_curvature) * max(v_ego, 8.0) ** 2
      friction_scale = interp(turn_lat_accel, TURN_LAT_ACCEL_BP, _FRICTION_SCALE_V)
      friction = self.friction * (friction_scale + high_speed * (0.1 - friction_scale))
      friction_rate_gain = 0.75 - 0.25 * high_speed
      ff += friction * math.tanh((error_deadzone + friction_rate_gain * request_rate) * 0.1887)
      kp = interp(v_ego, INTERP_SPEEDS, self.kp)
      # damp the wheel toward the request's rate; the rack rings near 2 Hz without it
      wheel_damp = 0.0 if steering_pressed else (1.0 - high_speed) * kp * 0.05 * (wheel_rate - request_rate_ref)
      ff -= wheel_damp
      # half P on a straight, flat road; the cut goes through the feedforward so the integrator still holds a crown
      kp_load = max(interp(turn_lat_accel, TURN_LAT_ACCEL_BP, _ZERO_ONE),
                    interp(abs(params.roll) * ACCELERATION_DUE_TO_GRAVITY, _ROLL_LOAD_BP, _ZERO_ONE))
      kp_scale = 0.5 + 0.5 * kp_load
      ff -= (1.0 - interp(v_ego, _KP_SPEED_BP, (kp_scale, 1.0))) * kp * error
      ff += high_speed * 0.325 * self.friction * math.tanh((self.break_error.update(error) + 0.35 * break_rate) / 0.5)

      freeze_integrator = steer_limited_by_safety or steering_pressed or v_ego < 5
      error_rate_clean = error_rate - clip(error_rate, -0.3, 0.3)
      output_torque = self.pid.update(error, error_rate=error_rate_clean, feedforward=ff, speed=v_ego, freeze_integrator=freeze_integrator)

      # a swing the request isn't asking for: pass only the command's slow part
      command = output_torque + wheel_damp
      self.command_slow.update(command)
      if steering_pressed:
        self.command_slow.x = command
      swing_gate = interp(self.swing, _SWING_BP, _ZERO_ONE) * interp(v_ego, _SWING_SPEED_BP, _SWING_SPEED_V)
      swing_gate *= 1.0 - interp(abs(request_rate_ref), TURN_RATE_BP, _ZERO_ONE)
      swing_gate *= 1.0 - interp(turn_lat_accel, TURN_LAT_ACCEL_BP, _ZERO_ONE)
      swing_gate *= 1.0 - interp(abs(error), _SWING_ERR_BP, _ZERO_ONE)
      if not (steering_pressed or CS.leftBlinker or CS.rightBlinker):
        cap = SWING_CAP_FRICTION * self.friction
        output_torque += swing_gate * clip(self.command_slow.x - command, -cap, cap)
      output_torque = float(clip(output_torque, -self.steer_max, self.steer_max))

      pid_log.active = True
      pid_log.p = float(self.pid.p)
      pid_log.i = float(self.pid.i)
      pid_log.f = float(self.pid.f)
      pid_log.output = float(output_torque)
      pid_log.saturated = bool(self._check_saturation(self.steer_max - abs(output_torque) < 1e-3, CS, steer_limited_by_safety, curvature_limited))
    return output_torque, angle_steers_des, pid_log
