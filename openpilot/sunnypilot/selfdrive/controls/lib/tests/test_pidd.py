"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import math
from types import SimpleNamespace

import numpy as np

from opendbc.car.car_helpers import interfaces
from opendbc.car.honda.values import CAR as HONDA
from opendbc.car.hyundai.values import CAR as HYUNDAI
from opendbc.car.interfaces import get_torque_params
from opendbc.car.nissan.values import CAR as NISSAN
from opendbc.car.structs import car
from opendbc.car.toyota.values import CAR as TOYOTA
from opendbc.car.vehicle_model import VehicleModel
from openpilot.cereal import log
from openpilot.common.mock.generators import generate_deviceMotion
from openpilot.common.params import Params
from openpilot.common.realtime import DT_CTRL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.car.helpers import convert_to_capnp
from openpilot.selfdrive.locationd.helpers import Pose
from openpilot.selfdrive.locationd.torqued import TorqueEstimator
from openpilot.sunnypilot.selfdrive.car import interfaces as sunnypilot_interfaces
from openpilot.sunnypilot.selfdrive.controls.controlsd_ext import ControlsExt
from openpilot.sunnypilot.selfdrive.controls.lib.pidd import LatControlPidd, PIDD_VERSION, pidd_selected


def setup_car(car_name):
  CarInterface = interfaces[car_name]
  CP = CarInterface.get_non_essential_params(car_name)
  CP_SP = CarInterface.get_non_essential_params_sp(CP, car_name)
  CI = CarInterface(CP, CP_SP)
  sunnypilot_interfaces.setup_interfaces(CI)
  return CI


def make_controller(CI):
  return LatControlPidd(CI.CP.as_reader(), convert_to_capnp(CI.CP_SP).as_reader(), CI, DT_CTRL)


def drive(controller, CS, VM, angles, curvature=0.0):
  params = log.VehicleParameters.new_message()
  pose = Pose.from_device_motion(generate_deviceMotion().deviceMotion)
  return [controller.update(True, CS, VM, params, False, curvature, pose, False, 0.2)[0] for CS.steeringAngleDeg in angles]


class TestPidd(OpenpilotTestCase):
  def setup_method(self):
    self.params = Params()
    self.params.put_bool("EnforceTorqueControl", True, block=True)
    self.params.put("TorqueControlTune", PIDD_VERSION, block=True)

  def test_selected_on_any_torque_car(self):
    for car_name in (HONDA.HONDA_CIVIC, TOYOTA.TOYOTA_RAV4, HYUNDAI.KIA_NIRO_EV, HYUNDAI.KIA_STINGER):
      CI = setup_car(car_name)
      assert CI.CP.lateralTuning.which() == 'pid'
      assert pidd_selected(CI.CP.as_reader())

  def test_needs_enforce_torque(self):
    self.params.remove("EnforceTorqueControl")
    assert setup_car(HYUNDAI.KIA_NIRO_EV).CP.lateralTuning.which() == 'torque'

  def test_not_on_angle_cars(self):
    CI = setup_car(NISSAN.NISSAN_LEAF)
    assert CI.CP.steerControlType == car.CarParams.SteerControlType.angle
    assert not self.params.get_bool("EnforceTorqueControl")

  def test_controlsd_builds_it(self):
    CI = setup_car(HYUNDAI.KIA_STINGER)
    ext = SimpleNamespace(params=self.params, CP=CI.CP.as_reader(), CP_SP=convert_to_capnp(CI.CP_SP).as_reader())
    assert isinstance(ControlsExt.initialize_lateral_control(ext, None, CI, DT_CTRL), LatControlPidd)

  def test_selection_follows_car_params(self):
    # params changing after card picked pidd must not leave controlsd with a pid that has no gains
    CI = setup_car(HYUNDAI.KIA_NIRO_EV)
    self.params.remove("EnforceTorqueControl")
    self.params.put("TorqueControlTune", 1.0, block=True)
    ext = SimpleNamespace(params=self.params, CP=CI.CP.as_reader(), CP_SP=convert_to_capnp(CI.CP_SP).as_reader())
    assert isinstance(ControlsExt.initialize_lateral_control(ext, None, CI, DT_CTRL), LatControlPidd)

  def test_damps_wheel_swing(self):
    CI = setup_car(HONDA.HONDA_CIVIC)
    VM = VehicleModel(CI.CP)
    corr = {}
    for pressed in (False, True):
      controller = make_controller(CI)
      CS = car.CarState.new_message(vEgo=8.0, steeringPressed=pressed)
      angles = [2.0 * math.sin(2 * math.pi * 2.0 * i * DT_CTRL) for i in range(300)]
      out = drive(controller, CS, VM, angles)[100:]
      rate = [math.cos(2 * math.pi * 2.0 * i * DT_CTRL) for i in range(100, 300)]
      corr[pressed] = float(np.corrcoef(out, rate)[0, 1])
    assert corr[False] < corr[True] - 0.3

  def test_output_within_steer_max(self):
    CI = setup_car(HYUNDAI.KIA_NIRO_EV)
    controller = make_controller(CI)
    controller.pid = SimpleNamespace(p=0.0, i=0.0, f=0.0, reset=lambda: None,
                                     update=lambda *args, **kwargs: controller.steer_max)
    CS = car.CarState.new_message(vEgo=8.0)
    out = drive(controller, CS, VehicleModel(CI.CP), [2.0 * math.sin(2 * math.pi * 2.5 * i * DT_CTRL) for i in range(500)])
    assert max(abs(x) for x in out) <= controller.steer_max

  def test_reset_clears_swing_gate(self):
    CI = setup_car(HYUNDAI.KIA_NIRO_EV)
    controller = make_controller(CI)
    drive(controller, car.CarState.new_message(vEgo=8.0), VehicleModel(CI.CP), [30.0] * 200, curvature=-0.02)
    controller.reset()
    assert not controller.command_slow.initialized

  def test_live_torque_params_rescale_gains_and_compiled_pid_tables(self):
    CI = setup_car(HYUNDAI.KIA_STINGER)
    controller = make_controller(CI)
    kp = list(controller.kp)
    # Verify compiled PIDController tables (not just raw _k_p) actually produce non-zero gains
    controller.pid.speed = 15.0
    kp_15_init = controller.pid.k_p
    assert kp_15_init > 0.0
    assert controller.pid.k_i > 0.0
    assert controller.pid.k_d > 0.0

    controller.update_torque_parameters(2 * controller.lat_accel_factor, 0.0, controller.friction)
    assert np.allclose(controller.kp, [k / 2 for k in kp])
    assert np.allclose(controller.pid._k_p[1], controller.kp)
    self.assertAlmostEqual(controller.pid.k_p, kp_15_init / 2.0, places=6)

    controller.update_torque_parameters(0.5 * controller.offline_lat_accel_factor, 0.0, 0.0)
    assert np.allclose(controller.kp, kp)
    self.assertAlmostEqual(controller.pid.k_p, kp_15_init, places=6)

  def test_reusable_pid_log_and_measured_curvature_kwarg(self):
    CI = setup_car(HYUNDAI.KIA_STINGER)
    controller = make_controller(CI)
    VM = VehicleModel(CI.CP)
    params = log.VehicleParameters.new_message()
    pose = Pose.from_device_motion(generate_deviceMotion().deviceMotion)
    CS = car.CarState.new_message(vEgo=20.0, steeringAngleDeg=3.0)
    reusable_log = log.ControlsState.LateralPIDState.new_message()

    # Active tick populates pid_log in-place with non-zero P output
    torque, _, ret_log = controller.update(True, CS, VM, params, False, 0.005, pose, False, 0.2,
                                           measured_curvature=0.0, pid_log=reusable_log)
    assert ret_log is reusable_log
    assert reusable_log.active
    assert abs(torque) > 0.0
    assert abs(reusable_log.p) > 0.0

    # Inactive tick clears stale active fields on the reused pid_log
    torque_off, _, ret_log_off = controller.update(False, CS, VM, params, False, 0.005, pose, False, 0.2,
                                                   measured_curvature=0.0, pid_log=reusable_log)
    assert ret_log_off is reusable_log
    assert torque_off == 0.0
    assert not reusable_log.active
    assert reusable_log.p == 0.0
    assert reusable_log.i == 0.0
    assert reusable_log.f == 0.0
    assert reusable_log.output == 0.0
    assert not reusable_log.saturated

  def test_torqued_learns_under_pidd(self):
    estimator = TorqueEstimator(setup_car(HYUNDAI.KIA_STINGER).CP.as_reader())
    offline = get_torque_params()[HYUNDAI.KIA_STINGER]
    self.assertAlmostEqual(estimator.offline_latAccelFactor, offline['LAT_ACCEL_FACTOR'], places=6)
    self.assertAlmostEqual(estimator.offline_friction, offline['FRICTION'], places=6)
    assert estimator.max_lataccel_factor > estimator.min_lataccel_factor
