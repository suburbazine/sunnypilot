from openpilot.cereal import log
from openpilot.selfdrive.selfdrived.events import Events, ET
from openpilot.common.realtime import DT_CTRL

State = log.SelfdriveState.OpenpilotState

SOFT_DISABLE_TIME = 3  # seconds
SOFT_DISABLE_FRAMES = int(SOFT_DISABLE_TIME / DT_CTRL)
ACTIVE_STATES = frozenset((State.enabled, State.softDisabling, State.overriding))
ENABLED_STATES = frozenset((State.preEnabled, *ACTIVE_STATES))


class StateMachine:
  def __init__(self):
    self.current_alert_types = [ET.PERMANENT]
    self.state = State.disabled
    self.soft_disable_timer = 0

  def update(self, events: Events):
    # decrement the soft disable timer at every step, as it's reset on
    # entrance in SOFT_DISABLING state
    t = self.soft_disable_timer
    self.soft_disable_timer = t - 1 if t > 0 else 0

    state = self.state
    if not events.events:
      if state == State.enabled:
        self.current_alert_types = [ET.PERMANENT, ET.WARNING]
        return True, True
      if state == State.disabled:
        self.current_alert_types = [ET.PERMANENT]
        return False, False

    alert_types = [ET.PERMANENT]

    # ENABLED, SOFT DISABLING, PRE ENABLING, OVERRIDING
    if state != State.disabled:
      # user and immediate disable always have priority in a non-disabled state
      if events.contains(ET.IMMEDIATE_DISABLE):
        state = State.disabled
        alert_types.append(ET.IMMEDIATE_DISABLE)

      elif events.contains(ET.USER_DISABLE):
        state = State.disabled
        alert_types.append(ET.USER_DISABLE)

      else:
        # ENABLED
        if state == State.enabled:
          if events.contains(ET.SOFT_DISABLE):
            state = State.softDisabling
            self.soft_disable_timer = SOFT_DISABLE_FRAMES
            alert_types.append(ET.SOFT_DISABLE)

          elif events.contains(ET.OVERRIDE_LATERAL) or events.contains(ET.OVERRIDE_LONGITUDINAL):
            state = State.overriding
            alert_types.append(ET.OVERRIDE_LATERAL)
            alert_types.append(ET.OVERRIDE_LONGITUDINAL)

        # SOFT DISABLING
        elif state == State.softDisabling:
          if not events.contains(ET.SOFT_DISABLE):
            # no more soft disabling condition, so go back to ENABLED
            state = State.enabled

          elif self.soft_disable_timer > 0:
            alert_types.append(ET.SOFT_DISABLE)

          elif self.soft_disable_timer <= 0:
            state = State.disabled

        # PRE ENABLING
        elif state == State.preEnabled:
          if not events.contains(ET.PRE_ENABLE):
            state = State.enabled
          else:
            alert_types.append(ET.PRE_ENABLE)

        # OVERRIDING
        elif state == State.overriding:
          if events.contains(ET.SOFT_DISABLE):
            state = State.softDisabling
            self.soft_disable_timer = SOFT_DISABLE_FRAMES
            alert_types.append(ET.SOFT_DISABLE)
          elif not (events.contains(ET.OVERRIDE_LATERAL) or events.contains(ET.OVERRIDE_LONGITUDINAL)):
            state = State.enabled
          else:
            alert_types.append(ET.OVERRIDE_LATERAL)
            alert_types.append(ET.OVERRIDE_LONGITUDINAL)

    # DISABLED
    elif state == State.disabled:
      if events.contains(ET.ENABLE):
        if events.contains(ET.NO_ENTRY):
          alert_types.append(ET.NO_ENTRY)

        else:
          if events.contains(ET.PRE_ENABLE):
            state = State.preEnabled
          elif events.contains(ET.OVERRIDE_LATERAL) or events.contains(ET.OVERRIDE_LONGITUDINAL):
            state = State.overriding
          else:
            state = State.enabled
          alert_types.append(ET.ENABLE)

    self.state = state
    # Check if openpilot is engaged and actuators are enabled
    enabled = state in ENABLED_STATES
    active = state in ACTIVE_STATES
    if active:
      alert_types.append(ET.WARNING)
    self.current_alert_types = alert_types
    return enabled, active

