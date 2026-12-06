from opendbc.car.structs import car
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N
from openpilot.common.pid import PIDController
from openpilot.selfdrive.modeld.constants import ModelConstants

CONTROL_N_T_IDX = ModelConstants.T_IDXS[:CONTROL_N]

LongCtrlState = car.CarControl.Actuators.LongControlState


def long_control_state_trans(CP_SP, active, long_control_state,
                             should_stop, brake_pressed, cruise_standstill):
  # Gas Interceptor
  cruise_standstill = cruise_standstill and not CP_SP.enableGasInterceptor

  starting_condition = (not should_stop and
                        not cruise_standstill and
                        not brake_pressed)

  if not active:
    long_control_state = LongCtrlState.off

  else:
    if long_control_state == LongCtrlState.off:
      if not starting_condition:
        long_control_state = LongCtrlState.stopping
      else:
        long_control_state = LongCtrlState.pid

    elif long_control_state == LongCtrlState.stopping:
      if starting_condition:
        long_control_state = LongCtrlState.pid

    elif long_control_state == LongCtrlState.pid:
      if should_stop:
        long_control_state = LongCtrlState.stopping

  return long_control_state

class LongControl:
  def __init__(self, CP, CP_SP):
    self.CP = CP
    self.CP_SP = CP_SP
    self._enable_gas_interceptor = bool(CP_SP.enableGasInterceptor)
    self._stop_accel = float(CP.stopAccel)
    self.long_control_state = LongCtrlState.off
    self.pid = PIDController(0.0, (CP.longitudinalTuning.kiBP, CP.longitudinalTuning.kiV),
                             rate=1 / DT_CTRL)
    self.last_output_accel = 0.0

  def reset(self):
    self.pid.reset()

  def update(self, active, CS, a_target, should_stop, accel_limits, v_ego=None):
    """Update longitudinal control. This updates the state machine and runs a PID loop"""
    neg_limit = accel_limits[0]
    pos_limit = accel_limits[1]
    self.pid.neg_limit = neg_limit
    self.pid.pos_limit = pos_limit

    state = self.long_control_state
    if not active:
      state = LongCtrlState.off
    elif state == LongCtrlState.pid:
      if should_stop:
        state = LongCtrlState.stopping
    else:
      # Only read CS.brakePressed / CS.cruiseState.standstill when needed (off / stopping)
      cruise_standstill = CS.cruiseState.standstill and not self._enable_gas_interceptor
      starting_condition = not should_stop and not cruise_standstill and not CS.brakePressed
      if state == LongCtrlState.off:
        state = LongCtrlState.pid if starting_condition else LongCtrlState.stopping
      elif state == LongCtrlState.stopping:
        if starting_condition:
          state = LongCtrlState.pid
    self.long_control_state = state

    if state == LongCtrlState.off:
      self.reset()
      output_accel = 0.0

    elif state == LongCtrlState.stopping:
      output_accel = self.last_output_accel
      if output_accel > self._stop_accel:
        output_accel = output_accel if output_accel < 0.0 else 0.0
        # TODO: can we just go straight to stopAccel?
        output_accel -= 1.0 * DT_CTRL  # m/s^2/s while trying to stop
      self.reset()

    else:  # LongCtrlState.pid
      error = a_target - CS.aEgo
      speed = CS.vEgo if v_ego is None else v_ego
      gas_pressed = CS.gasPressed
      if gas_pressed:
        self.pid.i = 0.0
      elif a_target < -0.5 and self.pid.i > 0.0:
        # Never let positive uphill integral trim fight firm or emergency braking
        self.pid.i = 0.0
      output_accel = self.pid.update(error, speed=speed,
                                     feedforward=a_target,
                                     freeze_integrator=gas_pressed)

    if output_accel < neg_limit:
      output_accel = neg_limit
    elif output_accel > pos_limit:
      output_accel = pos_limit
    self.last_output_accel = output_accel
    return output_accel
