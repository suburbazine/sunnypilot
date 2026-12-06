from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY

MAX_LAT_ACCEL = 2.8
MAX_ACCEL_OFFSET = 0.5
MAX_OFFSET_JERK = 0.5
LOOKAHEAD_TIME = 6.0


class CurveSpeed:
  def __init__(self, dt):
    self.dt = dt
    self.accel_offset = 0.0

  def reset(self):
    self.accel_offset = 0.0

  def update(self, model, roll):
    target = 0.0
    roll_accel = ACCELERATION_DUE_TO_GRAVITY * roll
    for t, v, yaw_rate in zip(model.position.t, model.velocity.x, model.orientationRate.z, strict=False):
      if t >= LOOKAHEAD_TIME:
        break
      # lat_accel = v * yaw_rate - ACCELERATION_DUE_TO_GRAVITY * (roll + predicted_roll)
      lat_accel = v * yaw_rate - roll_accel
      if abs(lat_accel) >= MAX_LAT_ACCEL:
        target = -MAX_ACCEL_OFFSET
        break
    max_step = MAX_OFFSET_JERK * self.dt
    lo = self.accel_offset - max_step
    hi = self.accel_offset + max_step
    if target < lo:
      self.accel_offset = lo
    elif target > hi:
      self.accel_offset = hi
    else:
      self.accel_offset = target
    return self.accel_offset
