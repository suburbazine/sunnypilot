class FirstOrderFilter:
  __slots__ = ("x", "dt", "alpha", "initialized")

  def __init__(self, x0, rc, dt, initialized=True):
    self.x = x0
    self.dt = dt
    self.update_alpha(rc)
    self.initialized = initialized

  def update_alpha(self, rc):
    self.alpha = self.dt / (rc + self.dt)

  def update(self, x):
    if self.initialized:
      alpha = self.alpha
      self.x = (1. - alpha) * self.x + alpha * x
    else:
      self.initialized = True
      self.x = x
    return self.x


class BounceFilter(FirstOrderFilter):
  __slots__ = ("velocity", "bounce")

  def __init__(self, x0, rc, dt, initialized=True, bounce=2):
    self.velocity = FirstOrderFilter(0.0, 0.15, dt)
    self.bounce = bounce
    super().__init__(x0, rc, dt, initialized)

  def update(self, x):
    super().update(x)
    dt = self.dt
    scale = dt * 60.0  # tuned at 60 fps
    vel = self.velocity
    vel.x += (x - self.x) * self.bounce * scale * dt
    vel.update(0.0)
    if abs(vel.x) < 1e-3:
      vel.x = 0.0
    self.x += vel.x
    return self.x
