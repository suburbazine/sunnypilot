#!/usr/bin/env python3
import math
import threading
import time
from numbers import Number

import numpy as np

from openpilot.cereal import log
from opendbc.car.structs import car
import openpilot.cereal.messaging as messaging
from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.common.realtime import config_realtime_process, DT_CTRL, Priority, Ratekeeper
from openpilot.common.swaglog import cloudlog

from opendbc.car.car_helpers import interfaces
from opendbc.car.vehicle_model import VehicleModel
from openpilot.selfdrive.controls.lib.drive_helpers import clip_curvature
from openpilot.selfdrive.controls.lib.latcontrol import LatControl
from openpilot.selfdrive.controls.lib.latcontrol_pid import LatControlPID
from openpilot.selfdrive.controls.lib.latcontrol_angle import LatControlAngle, STEER_ANGLE_SATURATION_THRESHOLD
from openpilot.selfdrive.controls.lib.latcontrol_curvature import LatControlCurvature
from openpilot.selfdrive.controls.lib.latcontrol_torque import LatControlTorque
from openpilot.sunnypilot.selfdrive.controls.lib.latcontrol_torque_v0 import LatControlTorque as LatControlTorqueV0
from openpilot.selfdrive.controls.lib.longcontrol import LongControl
from openpilot.selfdrive.modeld.modeld import LAT_SMOOTH_SECONDS
from openpilot.selfdrive.locationd.helpers import PoseCalibrator, Pose

from openpilot.sunnypilot.selfdrive.controls.controlsd_ext import ControlsExt
from openpilot.sunnypilot.selfdrive.controls.lib.pidd import LatControlPidd, pidd_selected

State = log.SelfdriveState.OpenpilotState
LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection

ACTUATOR_FIELDS = tuple(car.CarControl.Actuators.schema.fields.keys())


class _CalibratedVec3:
  __slots__ = ('x', 'y', 'z', 'roll', 'pitch', 'yaw')

  def __init__(self, x: float, y: float, z: float):
    self.x = x
    self.y = y
    self.z = z
    self.roll = x
    self.pitch = y
    self.yaw = z

  @property
  def xyz(self) -> np.ndarray:
    return np.array((self.x, self.y, self.z))


class _CalibratedPoseLite:
  __slots__ = ('orientation', 'angular_velocity')

  def __init__(self, orientation: _CalibratedVec3, angular_velocity: _CalibratedVec3):
    self.orientation = orientation
    self.angular_velocity = angular_velocity


def _calibrate_pose_fast(dm, calib_rot: tuple[float, ...]) -> tuple[list[float], list[float]]:
  """Fast pure-math equivalent of PoseCalibrator._ned_from_calib + angular_velocity rotation."""
  orient = dm.orientationNED
  phi = orient.x
  theta = orient.y
  psi = orient.z

  cx = math.cos(phi)
  sx = math.sin(phi)
  cy = math.cos(theta)
  sy = math.sin(theta)
  cz = math.cos(psi)
  sz = math.sin(psi)

  # Z-Y-X Euler to 3x3 rotation matrix: Rz @ Ry @ Rx
  m00 = cy * cz
  m01 = sx * sy * cz - cx * sz
  m02 = cx * sy * cz + sx * sz
  m10 = cy * sz
  m11 = sx * sy * sz + cx * cz
  m12 = cx * sy * sz - sx * cz
  m20 = -sy
  m21 = sx * cy
  m22 = cx * cy

  c00, c01, c02, c10, c11, c12, c20, c21, c22 = calib_rot

  # ned_from_calib = ned_from_device @ calib_from_device.T
  r00 = m00 * c00 + m01 * c01 + m02 * c02
  r01 = m00 * c10 + m01 * c11 + m02 * c12
  r02 = m00 * c20 + m01 * c21 + m02 * c22
  r10 = m10 * c00 + m11 * c01 + m12 * c02
  r11 = m10 * c10 + m11 * c11 + m12 * c12
  r12 = m10 * c20 + m11 * c21 + m12 * c22
  r20 = m20 * c00 + m21 * c01 + m22 * c02
  r21 = m20 * c10 + m21 * c11 + m22 * c12
  r22 = m20 * c20 + m21 * c21 + m22 * c22

  # rot2quat_single (exact match to openpilot.common.transformations.transformations)
  trace = r00 + r11 + r22
  if trace > 0.0:
    s = 0.5 / math.sqrt(trace + 1.0)
    qw = 0.25 / s
    qx = (r21 - r12) * s
    qy = (r02 - r20) * s
    qz = (r10 - r01) * s
  elif r00 > r11 and r00 > r22:
    s = 2.0 * math.sqrt(1.0 + r00 - r11 - r22)
    qw = (r21 - r12) / s
    qx = 0.25 * s
    qy = (r01 + r10) / s
    qz = (r02 + r20) / s
  elif r11 > r22:
    s = 2.0 * math.sqrt(1.0 + r11 - r00 - r22)
    qw = (r02 - r20) / s
    qx = (r01 + r10) / s
    qy = 0.25 * s
    qz = (r12 + r21) / s
  else:
    s = 2.0 * math.sqrt(1.0 + r22 - r00 - r11)
    qw = (r10 - r01) / s
    qx = (r02 + r20) / s
    qy = (r12 + r21) / s
    qz = 0.25 * s

  if qw < 0.0:
    qw = -qw
    qx = -qx
    qy = -qy
    qz = -qz

  # quat2euler_single
  gamma = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
  sin_arg = 2.0 * (qw * qy - qz * qx)
  if sin_arg < -1.0:
    sin_arg = -1.0
  elif sin_arg > 1.0:
    sin_arg = 1.0
  e_theta = math.asin(sin_arg)
  e_psi = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

  # angular_velocity_calib = calib_from_device @ angularVelocityDevice
  av = dm.angularVelocityDevice
  ax = av.x
  ay = av.y
  az = av.z
  w0 = c00 * ax + c01 * ay + c02 * az
  w1 = c10 * ax + c11 * ay + c12 * az
  w2 = c20 * ax + c21 * ay + c22 * az

  return [gamma, e_theta, e_psi], [w0, w1, w2]


class Controls(ControlsExt):
  def __init__(self) -> None:
    self.params = Params()
    cloudlog.info("controlsd is waiting for CarParams")
    self.CP = messaging.log_from_bytes(self.params.get("CarParams", block=True), car.CarParams)
    cloudlog.info("controlsd got CarParams")

    # Initialize sunnypilot controlsd extension and base model state
    ControlsExt.__init__(self, self.CP, self.params)

    self.CI = interfaces[self.CP.carFingerprint](self.CP, self.CP_SP)

    self.sm = messaging.SubMaster(['lateralDelay', 'vehicleParameters', 'lateralTorqueParameters', 'modelV2', 'selfdriveState',
                                   'extrinsicsCalibration', 'deviceMotion', 'longitudinalPlan', 'lateralManeuverPlan', 'carState', 'carOutput',
                                   'driverMonitoringState', 'onroadEvents', 'driverAssistance'] + self.sm_services_ext,
                                  poll='selfdriveState')
    self.pm = messaging.PubMaster(['carControl', 'controlsState'] + self.pm_services_ext)

    # Hoist immutable CarParams / CarParamsSP fields out of 100 Hz loop
    self._lat_tuning = self.CP.lateralTuning.which()
    self._is_torque_tuning = (self._lat_tuning == 'torque')
    self._is_angle_control = (self.CP.steerControlType == car.CarParams.SteerControlType.angle)
    self._is_curvature_control = (self.CP.steerControlType == car.CarParams.SteerControlType.curvature)
    self._is_pid_tuning = (self._lat_tuning == 'pid')
    self._min_steer_speed = max(self.CP.minSteerSpeed, 0.3)
    self._steer_at_standstill = bool(self.CP.steerAtStandstill)
    self._long_control_enabled = bool(self.CP.openpilotLongitudinalControl or not self.CP_SP.pcmCruiseSpeed)
    self._pcm_cruise = bool(self.CP.pcmCruise)

    self.steer_limited_by_safety = False
    self.curvature = 0.0
    self.desired_curvature = 0.0

    self.pose_calibrator = PoseCalibrator()
    self._calib_rot: tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    self.calibrated_pose: Pose | _CalibratedPoseLite | None = None
    self._orientation_ned_list: list[float] | None = None
    self._angular_velocity_list: list[float] | None = None

    self.LoC = LongControl(self.CP, self.CP_SP)
    self.VM = VehicleModel(self.CP)
    self.LaC: LatControl
    if self._is_angle_control:
      self.LaC = LatControlAngle(self.CP, self.CP_SP, self.CI, DT_CTRL)
    elif self._is_curvature_control:
      self.LaC = LatControlCurvature(self.CP, self.CP_SP, self.CI, DT_CTRL)
    elif self._is_pid_tuning and not pidd_selected(self.CP):
      self.LaC = LatControlPID(self.CP, self.CP_SP, self.CI, DT_CTRL)
    elif self._is_torque_tuning:
      self.LaC = LatControlTorque(self.CP, self.CP_SP, self.CI, DT_CTRL)
    else:
      self.LaC = None  # initialized by ControlsExt.initialize_lateral_control (e.g. pidd)

    self.LaC = ControlsExt.initialize_lateral_control(self, self.LaC, self.CI, DT_CTRL)

    # Derive lateralControlState union field from final self.LaC (after EnforceTorqueControl / V0 / pidd swap)
    if isinstance(self.LaC, (LatControlTorque, LatControlTorqueV0)):
      self._lac_log_field = 'torqueState'
    elif isinstance(self.LaC, LatControlAngle):
      self._lac_log_field = 'angleState'
    elif isinstance(self.LaC, LatControlCurvature):
      self._lac_log_field = 'curvatureState'
    elif isinstance(self.LaC, (LatControlPID, LatControlPidd)):
      self._lac_log_field = 'pidState'
    else:
      self._lac_log_field = None

    # Reusable fixed-schema controlsState builder (zero List/Text fields -> zero arena growth)
    self._cs_send = messaging.new_message('controlsState')
    self._cs = self._cs_send.controlsState
    self._cs_lac_log = self._cs.lateralControlState.init(self._lac_log_field) if self._lac_log_field is not None else None

    # Per-tick handoff from state_control -> publish -> run_ext
    self._cc_send = None
    self._cc = None
    self._lat_active = False
    self._tick_enabled = False
    self._tick_long_active = False
    self._tick_torque = 0.0
    self._tick_angle_deg = 0.0
    self._tick_can_valid = False
    self._tick_cs = None
    self._tick_ss = None
    self._tick_ss_sp = None

    # Sub-rate service caches (initialized to -1 so frame 0 always populates)
    self._last_vp_frame = -1
    self._lp_angle_offset_deg = 0.0
    self._lp_roll = 0.0

    self._last_tp_frame = -1
    self._last_model_frame = -1
    self._model_lane_change_active = False
    self._model_left_blinker = False
    self._model_right_blinker = False
    self._model_desired_curvature = 0.0

    self._last_ext_lat_delay: float | None = None

    self._last_long_plan_frame = -1
    self._long_plan_a_target = 0.0
    self._long_plan_should_stop = False
    self._long_plan_has_lead = False

    self._last_lat_delay_ctl_frame = -1
    self._lat_delay = LAT_SMOOTH_SECONDS

    self._last_onroad_events_frame = -1
    self._override_longitudinal = False

    self._last_dms_frame = -1
    self._dms_no_response_force_decel = False

    self._last_da_frame = -1
    self._da_left_depart = False
    self._da_right_depart = False

    self._last_lmp_frame = -1
    self._lmp_desired_curvature = 0.0

  def update(self):
    sm = self.sm
    sm.update(15)
    if sm.updated["extrinsicsCalibration"]:
      self.pose_calibrator.feed_extrinsics_calibration(sm['extrinsicsCalibration'])
      m = self.pose_calibrator.calib_from_device
      self._calib_rot = (
        float(m[0, 0]), float(m[0, 1]), float(m[0, 2]),
        float(m[1, 0]), float(m[1, 1]), float(m[1, 2]),
        float(m[2, 0]), float(m[2, 1]), float(m[2, 2]),
      )
    if sm.updated["deviceMotion"]:
      orient_list, ang_vel_list = _calibrate_pose_fast(sm['deviceMotion'], self._calib_rot)
      self._orientation_ned_list = orient_list
      self._angular_velocity_list = ang_vel_list
      self.calibrated_pose = _CalibratedPoseLite(
        _CalibratedVec3(orient_list[0], orient_list[1], orient_list[2]),
        _CalibratedVec3(ang_vel_list[0], ang_vel_list[1], ang_vel_list[2]),
      )

  def state_control(self):
    sm = self.sm
    sm_updated = sm.updated
    sm_recv_frame = sm.recv_frame

    CS = sm['carState']
    v_ego = CS.vEgo

    # Update VehicleModel (vehicleParameters is 20 Hz)
    lp = sm['vehicleParameters']
    vp_rf = sm_recv_frame['vehicleParameters']
    if sm_updated['vehicleParameters'] or vp_rf != self._last_vp_frame:
      self._last_vp_frame = vp_rf
      stiff = lp.stiffnessFactor
      sr = lp.steerRatio
      self.VM.update_params(stiff if stiff > 0.1 else 0.1, sr if sr > 0.1 else 0.1)
      self._lp_angle_offset_deg = lp.angleOffsetDeg
      self._lp_roll = lp.roll

    steer_angle_without_offset = math.radians(CS.steeringAngleDeg - self._lp_angle_offset_deg)
    self.curvature = -self.VM.calc_curvature(steer_angle_without_offset, v_ego, self._lp_roll)

    # Cache modelV2 fields (20 Hz)
    mv2_rf = sm_recv_frame['modelV2']
    model_updated = sm_updated['modelV2'] or mv2_rf != self._last_model_frame
    if model_updated:
      self._last_model_frame = mv2_rf
      model_v2 = sm['modelV2']
      meta = model_v2.meta
      lc_active = meta.laneChangeState != LaneChangeState.off
      self._model_lane_change_active = lc_active
      if lc_active:
        lc_dir = meta.laneChangeDirection
        self._model_left_blinker = lc_dir == LaneChangeDirection.left
        self._model_right_blinker = lc_dir == LaneChangeDirection.right
      self._model_desired_curvature = model_v2.action.desiredCurvature

    # Update Torque Params (lateralTorqueParameters is 4 Hz)
    if self._is_torque_tuning:
      ext = self.LaC.extension
      tp_rf = sm_recv_frame['lateralTorqueParameters']
      if sm_updated['lateralTorqueParameters'] or tp_rf != self._last_tp_frame or ext.torque_override_enabled:
        if sm.alive['lateralTorqueParameters'] and sm.freq_ok['lateralTorqueParameters'] and sm.valid['lateralTorqueParameters']:
          torque_params = sm['lateralTorqueParameters']
          if torque_params.useParams:
            self._last_tp_frame = tp_rf
            self.LaC.update_torque_parameters(torque_params.latAccelFactorFiltered, torque_params.latAccelOffsetFiltered,
                                               torque_params.frictionCoefficientFiltered)
            ext.update_limits()
          else:
            self._last_tp_frame = tp_rf

      if model_updated:
        ext.update_model_v2(sm['modelV2'])

      if self.lat_delay != self._last_ext_lat_delay:
        self._last_ext_lat_delay = self.lat_delay
        ext.update_lateral_lag(self.lat_delay)

    # Cache longitudinalPlan fields (20 Hz)
    lp_rf = sm_recv_frame['longitudinalPlan']
    if sm_updated['longitudinalPlan'] or lp_rf != self._last_long_plan_frame:
      self._last_long_plan_frame = lp_rf
      long_plan = sm['longitudinalPlan']
      self._long_plan_a_target = long_plan.aTarget
      self._long_plan_should_stop = long_plan.shouldStop
      self._long_plan_has_lead = long_plan.hasLead

    # Cache onroadEvents overrideLongitudinal (1 Hz or on change)
    oe_rf = sm_recv_frame['onroadEvents']
    if sm_updated['onroadEvents'] or oe_rf != self._last_onroad_events_frame:
      self._last_onroad_events_frame = oe_rf
      self._override_longitudinal = any(e.overrideLongitudinal for e in sm['onroadEvents'])

    ss = sm['selfdriveState']
    ss_sp = sm['selfdriveStateSP']

    # Populate carControl directly inside the Event wrapper (eliminates double alloc + deep copy)
    cc_send = messaging.new_message('carControl')
    CC = cc_send.carControl
    self._cc_send = cc_send
    self._cc = CC

    enabled = ss.enabled
    CC.enabled = enabled

    # Check which actuators can be enabled
    standstill = abs(v_ego) <= self._min_steer_speed or CS.standstill

    # Get which state to use for active lateral control
    _lat_active = self.get_lat_active(sm, CS=CS, ss_sp=ss_sp, ss=ss)
    self._lat_active = _lat_active

    lat_active = _lat_active and not CS.steerFaultTemporary and not CS.steerFaultPermanent and \
                 (not standstill or self._steer_at_standstill)
    long_active = enabled and not self._override_longitudinal and self._long_control_enabled
    CC.latActive = lat_active
    CC.longActive = long_active

    actuators = CC.actuators
    actuators.longControlState = self.LoC.long_control_state

    # Enable blinkers while lane changing
    if self._model_lane_change_active:
      CC.leftBlinker = self._model_left_blinker
      CC.rightBlinker = self._model_right_blinker

    if not lat_active:
      self.LaC.reset()
    if not long_active:
      self.LoC.reset()

    # accel PID loop
    pid_accel_limits = self.CI.get_pid_accel_limits(self.CP, self.CP_SP, v_ego, CS.vCruise * CV.KPH_TO_MS)
    accel_val = float(self.LoC.update(long_active, CS, self._long_plan_a_target, self._long_plan_should_stop, pid_accel_limits, v_ego=v_ego))

    # Steering PID loop and lateral MPC
    # Reset desired curvature to current to avoid violating the limits on engage
    if sm.valid['lateralManeuverPlan']:
      lmp_rf = sm_recv_frame['lateralManeuverPlan']
      if sm_updated['lateralManeuverPlan'] or lmp_rf != self._last_lmp_frame:
        self._last_lmp_frame = lmp_rf
        self._lmp_desired_curvature = sm['lateralManeuverPlan'].desiredCurvature
      new_desired_curvature = self._lmp_desired_curvature if lat_active else self.curvature
    else:
      new_desired_curvature = self._model_desired_curvature if lat_active else self.curvature
    self.desired_curvature, curvature_limited = clip_curvature(v_ego, self.desired_curvature, new_desired_curvature, self._lp_roll)

    # lateralDelay is 4 Hz
    ld_rf = sm_recv_frame['lateralDelay']
    if sm_updated['lateralDelay'] or ld_rf != self._last_lat_delay_ctl_frame:
      self._last_lat_delay_ctl_frame = ld_rf
      self._lat_delay = sm["lateralDelay"].lateralDelay + LAT_SMOOTH_SECONDS

    curv_val = float(self.desired_curvature)
    steer, lateral_output, lac_log = self.LaC.update(lat_active, CS, self.VM, lp,
                                                     self.steer_limited_by_safety, self.desired_curvature,
                                                     self.calibrated_pose, curvature_limited, self._lat_delay,
                                                     measured_curvature=self.curvature, pid_log=self._cs_lac_log)
    torque_val = float(steer)
    if self._is_curvature_control:
      curv_val = float(lateral_output)
      angle_val = 0.0
    else:
      angle_val = float(lateral_output)

    # Write actuators and ensure no NaNs/Infs without per-field capnp reflection
    actuators.accel = accel_val
    actuators.torque = torque_val
    actuators.curvature = curv_val
    if not self._is_curvature_control:
      actuators.steeringAngleDeg = angle_val

    if not (math.isfinite(accel_val) and math.isfinite(torque_val) and math.isfinite(curv_val) and math.isfinite(angle_val)):
      for p in ACTUATOR_FIELDS:
        attr = getattr(actuators, p)
        if not isinstance(attr, Number):
          continue
        if not math.isfinite(attr):
          cloudlog.error(f"actuators.{p} not finite {actuators.to_dict()}")
          setattr(actuators, p, 0.0)
      torque_val = actuators.torque
      angle_val = actuators.steeringAngleDeg

    self._tick_enabled = enabled
    self._tick_long_active = long_active
    self._tick_torque = torque_val
    self._tick_angle_deg = angle_val
    self._tick_cs = CS
    self._tick_ss = ss
    self._tick_ss_sp = ss_sp

    return CC, lac_log

  def publish(self, CC, lac_log):
    sm = self.sm
    sm_updated = sm.updated
    sm_recv_frame = sm.recv_frame
    use_cached_cc = self._cc_send is not None and CC is self._cc

    CS = self._tick_cs if use_cached_cc and self._tick_cs is not None else sm['carState']
    ss = self._tick_ss if use_cached_cc and self._tick_ss is not None else sm['selfdriveState']
    enabled = self._tick_enabled if use_cached_cc else CC.enabled
    long_active = self._tick_long_active if use_cached_cc else CC.longActive

    # Orientation and angle rates can be useful for carcontroller
    # Only calibrated (car) frame is relevant for the carcontroller
    CC.currentCurvature = self.curvature
    if self._orientation_ned_list is not None:
      CC.orientationNED = self._orientation_ned_list
      CC.angularVelocity = self._angular_velocity_list
    elif self.calibrated_pose is not None:
      CC.orientationNED = self.calibrated_pose.orientation.xyz.tolist()
      CC.angularVelocity = self.calibrated_pose.angular_velocity.xyz.tolist()

    cs_cruise = CS.cruiseState
    cc_cruise = CC.cruiseControl
    cc_cruise.override = enabled and not long_active and self._long_control_enabled
    cc_cruise.cancel = cs_cruise.enabled and (not enabled or not self._pcm_cruise)
    cc_cruise.resume = enabled and cs_cruise.standstill and not (self._long_plan_should_stop if use_cached_cc else sm['longitudinalPlan'].shouldStop)

    hudControl = CC.hudControl
    hudControl.setSpeed = float(CS.vCruiseCluster * CV.KPH_TO_MS)
    hudControl.speedVisible = enabled
    hudControl.lanesVisible = enabled
    hudControl.leadVisible = self._long_plan_has_lead if use_cached_cc else sm['longitudinalPlan'].hasLead
    hudControl.leadDistanceBars = ss.personality.raw + 1
    hudControl.visualAlert = ss.alertHudVisual

    hudControl.rightLaneVisible = True
    hudControl.leftLaneVisible = True
    if sm.valid['driverAssistance']:
      da_rf = sm_recv_frame['driverAssistance']
      if sm_updated['driverAssistance'] or da_rf != self._last_da_frame:
        self._last_da_frame = da_rf
        da = sm['driverAssistance']
        self._da_left_depart = da.leftLaneDeparture
        self._da_right_depart = da.rightLaneDeparture
      hudControl.leftLaneDepart = self._da_left_depart
      hudControl.rightLaneDepart = self._da_right_depart

    lat_active_check = self._lat_active if use_cached_cc else self.get_lat_active(sm, CS=CS, ss=ss)
    if lat_active_check:
      co_out = sm['carOutput'].actuatorsOutput
      if self._is_angle_control:
        angle_deg = self._tick_angle_deg if use_cached_cc else CC.actuators.steeringAngleDeg
        self.steer_limited_by_safety = abs(angle_deg - co_out.steeringAngleDeg) > STEER_ANGLE_SATURATION_THRESHOLD
      else:
        torque = self._tick_torque if use_cached_cc else CC.actuators.torque
        self.steer_limited_by_safety = abs(torque - co_out.torque) > 1e-2

    # driverMonitoringState is 20 Hz
    dms_rf = sm_recv_frame['driverMonitoringState']
    if sm_updated['driverMonitoringState'] or dms_rf != self._last_dms_frame:
      self._last_dms_frame = dms_rf
      self._dms_no_response_force_decel = sm['driverMonitoringState'].noResponseForceDecel

    force_decel = bool(self._dms_no_response_force_decel or (ss.state == State.softDisabling))
    # trigger the car's stock driver monitoring escalation
    CC.driverMonitoringEscalation = force_decel

    can_valid = CS.canValid
    self._tick_can_valid = can_valid

    # TODO: both controlsState and carControl valids should be set by
    #       sm.all_checks(), but this creates a circular dependency

    # controlsState
    if lac_log is self._cs_lac_log and self._cs_lac_log is not None:
      cs_send = self._cs_send
      cs_send.logMonoTime = time.monotonic_ns()
      cs_send.valid = can_valid
      cs = self._cs
      cs.curvature = self.curvature
      cs.longitudinalPlanMonoTime = sm.logMonoTime['longitudinalPlan']
      cs.lateralPlanMonoTime = sm.logMonoTime['modelV2']
      cs.desiredCurvature = self.desired_curvature
      cs.longControlState = self.LoC.long_control_state
      cs.upAccelCmd = float(self.LoC.pid.p)
      cs.uiAccelCmd = float(self.LoC.pid.i)
      cs.ufAccelCmd = float(self.LoC.pid.f)
      cs.forceDecel = force_decel
      self.pm.send('controlsState', cs_send.to_bytes())
      if hasattr(cs_send, 'clear_write_flag'):
        cs_send.clear_write_flag()
    else:
      dat = messaging.new_message('controlsState')
      dat.valid = can_valid
      cs = dat.controlsState
      cs.curvature = self.curvature
      cs.longitudinalPlanMonoTime = sm.logMonoTime['longitudinalPlan']
      cs.lateralPlanMonoTime = sm.logMonoTime['modelV2']
      cs.desiredCurvature = self.desired_curvature
      cs.longControlState = self.LoC.long_control_state
      cs.upAccelCmd = float(self.LoC.pid.p)
      cs.uiAccelCmd = float(self.LoC.pid.i)
      cs.ufAccelCmd = float(self.LoC.pid.f)
      cs.forceDecel = force_decel
      if self._lac_log_field == 'angleState':
        cs.lateralControlState.angleState = lac_log
      elif self._lac_log_field == 'curvatureState':
        cs.lateralControlState.curvatureState = lac_log
      elif self._lac_log_field == 'pidState':
        cs.lateralControlState.pidState = lac_log
      elif self._lac_log_field == 'torqueState':
        cs.lateralControlState.torqueState = lac_log
      self.pm.send('controlsState', dat)

    # carControl
    if use_cached_cc:
      cc_send = self._cc_send
      self._cc_send = None
      self._cc = None
      cc_send.logMonoTime = time.monotonic_ns()
      cc_send.valid = can_valid
      self.pm.send('carControl', cc_send)
    else:
      cc_send = messaging.new_message('carControl')
      cc_send.valid = can_valid
      cc_send.carControl = CC
      self.pm.send('carControl', cc_send)

  def run(self):
    rk = Ratekeeper(100, print_delay_threshold=None)
    e = threading.Event()
    t = threading.Thread(target=self.params_thread_sp, args=(e, ), daemon=True)
    self._params_thread_started = True
    try:
      t.start()
      while True:
        self.update()
        CC, lac_log = self.state_control()
        self.publish(CC, lac_log)
        self.get_params_sp(self.sm)
        self.run_ext(self.sm, self.pm, can_valid=self._tick_can_valid, ss_sp=self._tick_ss_sp)
        rk.monitor_time()
    finally:
      self._params_thread_started = False
      e.set()
      t.join()


def main():
  config_realtime_process(4, Priority.CTRL_HIGH)
  controls = Controls()
  controls.run()


if __name__ == "__main__":
  main()
