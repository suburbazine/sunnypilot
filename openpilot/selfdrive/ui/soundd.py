from collections import deque
import math
import os
import numpy as np
import time
import wave


from openpilot.cereal import log, messaging, custom
from openpilot.common.basedir import BASEDIR
from openpilot.common.fast_math import clip, interp
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import Ratekeeper, set_core_affinity
from openpilot.common.utils import retry
from openpilot.common.swaglog import cloudlog

from openpilot.system import micd
from openpilot.common.hardware import HARDWARE

from openpilot.sunnypilot.selfdrive.ui.quiet_mode import QuietMode
from openpilot.sunnypilot.mando_ecs.can_bridge import ECS_SOUND_SOCK_PATH, EcsJsonReceiver
from openpilot.sunnypilot.mando_ecs.cluster_chime import ClusterChimeController

SAMPLE_RATE = 48000
SAMPLE_BUFFER = 4096 # (approx 100ms)
MAX_VOLUME = 1.0
MIN_VOLUME = 0.1
ALERT_RAMP_TIME = 4 # seconds to ramp to max volume for immediate warnings
SELFDRIVE_STATE_TIMEOUT = 5 # 5 seconds
FILTER_DT = 1. / (micd.SAMPLE_RATE / micd.FFT_SAMPLES)

AMBIENT_DB = 26 # DB where MIN_VOLUME is applied
DB_SCALE = 30 # AMBIENT_DB + DB_SCALE is where MAX_VOLUME is applied

VOLUME_BASE = 20
if HARDWARE.get_device_type() == "tizi":
  AMBIENT_DB = 30
  VOLUME_BASE = 10

AudibleAlert = log.SelfdriveState.AudibleAlert
AudibleAlertSP = custom.SelfdriveStateSP.AudibleAlert


sound_list_sp: dict[int, tuple[str, int | None, float]] = {
  # AudibleAlertSP, file name, play count (none for infinite)
  AudibleAlertSP.promptSingleLow: ("prompt_single_low.wav", 1, MAX_VOLUME),
  AudibleAlertSP.promptSingleHigh: ("prompt_single_high.wav", 1, MAX_VOLUME),
}

sound_list: dict[int, tuple[str, int | None, float]] = {
  # AudibleAlert, file name, play count (none for infinite)
  AudibleAlert.engage: ("engage.wav", 1, MAX_VOLUME),
  AudibleAlert.disengage: ("disengage.wav", 1, MAX_VOLUME),
  AudibleAlert.refuse: ("refuse.wav", 1, MAX_VOLUME),

  AudibleAlert.prompt: ("warning.wav", 1, MAX_VOLUME),
  AudibleAlert.promptRepeat: ("warning.wav", None, MAX_VOLUME),
  AudibleAlert.promptDistracted: ("dm_warning.wav", None, MAX_VOLUME),

  AudibleAlert.preAlert: ("pre_alert.wav", 1, MAX_VOLUME),

  AudibleAlert.warningSoft: ("critical.wav", None, MAX_VOLUME),
  AudibleAlert.warningImmediateSystem: ("critical.wav", None, MAX_VOLUME),
  AudibleAlert.warningImmediateUser: ("dm_critical.wav", None, MAX_VOLUME),

  **sound_list_sp,
}

# sunnypilot: immediate warnings ramp up in volume, without upstream's switch to a max sound
RAMP_ALERTS = (AudibleAlert.warningImmediateSystem, AudibleAlert.warningImmediateUser)


def check_selfdrive_timeout_alert(sm):
  ss_missing = time.monotonic() - sm.recv_time['selfdriveState']

  if ss_missing > SELFDRIVE_STATE_TIMEOUT:
    if (sm['selfdriveState'].enabled or sm['selfdriveStateSP'].mads.enabled) and (ss_missing - SELFDRIVE_STATE_TIMEOUT) < 10:
      return True

  return False


class Soundd(QuietMode):
  def __init__(self):
    super().__init__()

    self.load_sounds()

    self.current_alert = AudibleAlert.none
    self.current_volume = MIN_VOLUME
    self.current_sound_frame = 0

    self.ramp_start_volume = MIN_VOLUME
    self.ramp_start_time = 0.

    self.selfdrive_timeout_alert = False
    self.pending_stop = False

    self.spl_filter_weighted = FirstOrderFilter(0, 2.5, FILTER_DT, initialized=False)
    self._zero_buf = np.zeros(SAMPLE_BUFFER, dtype=np.float32)
    self._zero_buf.flags.writeable = False

    self.ecs_sounds: dict[str, np.ndarray] = {}
    self.ecs_clip_queue: deque[str] = deque(maxlen=4)
    self.current_ecs_clip: str | None = None
    self.current_ecs_frame = 0
    self.ecs_sound_rx: EcsJsonReceiver | None = None
    self._load_ecs_sounds()
    self.cluster_chime = ClusterChimeController(enabled=self.params.get_bool("HyundaiClusterChime"))

  def load_param(self) -> None:
    super().load_param()
    if self._frame % 20 == 0:  # 1.0 second
      self.cluster_chime.set_enabled(self.params.get_bool("HyundaiClusterChime"))

  def _load_ecs_sounds(self):
    ecs_dir = os.path.join(BASEDIR, "openpilot/selfdrive/assets/sounds/ecs")
    if not os.path.isdir(ecs_dir):
      return
    for fn in os.listdir(ecs_dir):
      if not fn.endswith(".wav"):
        continue
      try:
        with wave.open(os.path.join(ecs_dir, fn), 'r') as wavefile:
          if wavefile.getnchannels() == 1 and wavefile.getsampwidth() == 2 and wavefile.getframerate() == SAMPLE_RATE:
            length = wavefile.getnframes()
            samples = np.frombuffer(wavefile.readframes(length), dtype=np.int16).astype(np.float32) / (2**16 / 2)
            peak = float(np.max(np.abs(samples))) if samples.size else 0.0
            clip_name = fn[:-4]
            if peak > 1e-4:
              if clip_name == "wake":
                # Pure chime: normalize directly to 95% full-scale
                samples = samples * (0.95 / peak)
              else:
                # Spoken confirmation clips: gentle soft-limited loudness boost (~+7 dB RMS) for cabin clarity
                drive = 2.4
                samples = (np.tanh((samples / peak) * drive) / math.tanh(drive)) * 0.96
            self.ecs_sounds[clip_name] = samples.astype(np.float32)
      except Exception:
        pass

  def load_sounds(self):
    self.loaded_sounds: dict[int, np.ndarray] = {}

    # Load all sounds
    for sound in sound_list:
      filename, play_count, volume = sound_list[sound]

      with wave.open(BASEDIR + "/openpilot/selfdrive/assets/sounds/" + filename, 'r') as wavefile:
        assert wavefile.getnchannels() == 1
        assert wavefile.getsampwidth() == 2
        assert wavefile.getframerate() == SAMPLE_RATE

        length = wavefile.getnframes()
        self.loaded_sounds[sound] = np.frombuffer(wavefile.readframes(length), dtype=np.int16).astype(np.float32) / (2**16/2)

  def get_sound_data(self, frames): # get "frames" worth of data from the current alert sound, looping when required
    if self.should_play_sound(self.current_alert):
      ret = np.zeros(frames, dtype=np.float32)
      num_loops = sound_list[self.current_alert][1]
      sound_data = self.loaded_sounds[self.current_alert]
      written_frames = 0

      current_sound_frame = self.current_sound_frame % len(sound_data)
      loops = self.current_sound_frame // len(sound_data)

      while written_frames < frames and (num_loops is None or loops < num_loops):
        available_frames = sound_data.shape[0] - current_sound_frame
        frames_to_write = min(available_frames, frames - written_frames)
        ret[written_frames:written_frames+frames_to_write] = sound_data[current_sound_frame:current_sound_frame+frames_to_write]
        written_frames += frames_to_write
        self.current_sound_frame += frames_to_write
        current_sound_frame = self.current_sound_frame % len(sound_data)
        loops = self.current_sound_frame // len(sound_data)
        if self.pending_stop and current_sound_frame == 0:
          self.current_alert = AudibleAlert.none
          self.pending_stop = False
          break
      ret *= self.current_volume
      return ret

    if self.current_ecs_clip is None and self.ecs_clip_queue:
      clip_name = self.ecs_clip_queue.popleft()
      if clip_name in self.ecs_sounds:
        self.current_ecs_clip = clip_name
        self.current_ecs_frame = 0
    if self.current_ecs_clip is not None:
      ret = np.zeros(frames, dtype=np.float32)
      clip_data = self.ecs_sounds[self.current_ecs_clip]
      avail = clip_data.shape[0] - self.current_ecs_frame
      n = min(avail, frames)
      if n > 0:
        ret[:n] = clip_data[self.current_ecs_frame:self.current_ecs_frame + n]
        self.current_ecs_frame += n
      if self.current_ecs_frame >= clip_data.shape[0]:
        self.current_ecs_clip = None
        self.current_ecs_frame = 0
      # Play Mando ECS voice wake/confirmation feedback at 100% volume for cabin intelligibility
      if MAX_VOLUME != 1.0:
        ret *= MAX_VOLUME
      return ret

    if frames == SAMPLE_BUFFER:
      return self._zero_buf
    return np.zeros(frames, dtype=np.float32)

  def callback(self, data_out: np.ndarray, frames: int, time, status) -> None:
    if status:
      cloudlog.warning(f"soundd stream over/underflow: {status}")
    data_out[:frames, 0] = self.get_sound_data(frames)

  def update_alert(self, new_alert):
    current_alert_played_once = self.current_alert == AudibleAlert.none or self.current_sound_frame >= len(self.loaded_sounds[self.current_alert])
    # let looping sounds finish the current loop instead of cutting off mid tone
    if new_alert == AudibleAlert.none and self.current_alert != AudibleAlert.none and sound_list[self.current_alert][1] is None:
      self.cluster_chime.stop_looping()
      if current_alert_played_once:
        self.pending_stop = True
      else:
        self.current_alert = AudibleAlert.none
        self.current_sound_frame = 0
      return
    self.pending_stop = False
    if new_alert == AudibleAlert.none:
      self.cluster_chime.stop_looping()
    if self.current_alert != new_alert and (new_alert != AudibleAlert.none or current_alert_played_once):
      if new_alert in RAMP_ALERTS:
        self.ramp_start_volume = self.current_volume
        self.ramp_start_time = time.monotonic()
      self.current_alert = new_alert
      self.current_sound_frame = 0
      if new_alert != AudibleAlert.none and self.should_play_sound(new_alert):
        self.cluster_chime.trigger_alert(int(new_alert))

  def get_audible_alert(self, sm):
    if sm.updated['selfdriveState']:
      new_alert = sm['selfdriveState'].alertSound.raw
      self.update_alert(new_alert)
    elif check_selfdrive_timeout_alert(sm):
      self.update_alert(AudibleAlert.warningImmediateSystem)
      self.selfdrive_timeout_alert = True
    elif self.selfdrive_timeout_alert:
      self.update_alert(AudibleAlert.none)
      self.selfdrive_timeout_alert = False

  def calculate_volume(self, weighted_db):
    volume = ((weighted_db - AMBIENT_DB) / DB_SCALE) * (MAX_VOLUME - MIN_VOLUME) + MIN_VOLUME
    return math.pow(VOLUME_BASE, (clip(volume, MIN_VOLUME, MAX_VOLUME) - 1))

  @retry(attempts=10, delay=3)
  def get_stream(self, sd):
    # reload sounddevice to reinitialize portaudio
    sd._terminate()
    sd._initialize()
    return sd.OutputStream(channels=1, samplerate=SAMPLE_RATE, callback=self.callback, blocksize=SAMPLE_BUFFER)

  def soundd_thread(self):
    # sounddevice must be imported after forking processes
    import sounddevice as sd
    micd.patch_sounddevice(sd)

    sm = messaging.SubMaster(['selfdriveState', 'selfdriveStateSP', 'soundPressure'])
    self.ecs_sound_rx = EcsJsonReceiver(ECS_SOUND_SOCK_PATH)

    try:
      with self.get_stream(sd) as stream:
        rk = Ratekeeper(20)

        cloudlog.info(f"soundd stream started: {stream.samplerate=} {stream.channels=} {stream.dtype=} {stream.device=}, {stream.blocksize=}")
        while True:
          sm.update(0)

          self.load_param()

          if self.ecs_sound_rx is not None:
            for req in self.ecs_sound_rx.drain():
              clip = req.get("clip")
              if isinstance(clip, str) and clip in self.ecs_sounds:
                self.ecs_clip_queue.append(clip)
                if not self.should_play_sound(self.current_alert):
                  self.cluster_chime.trigger_ecs_clip(clip)

          # freeze volume during alerts or ECS voice clips to avoid mic feedback increasing volume
          if sm.updated['soundPressure']:
            self.spl_filter_weighted.update(sm["soundPressure"].soundPressureWeightedDb)
            if self.current_alert == AudibleAlert.none and self.current_ecs_clip is None:
              self.current_volume = self.calculate_volume(float(self.spl_filter_weighted.x))

          self.get_audible_alert(sm)

          # Ramp up immediate warning sounds over 4s
          if self.current_alert in RAMP_ALERTS:
            elapsed = time.monotonic() - self.ramp_start_time
            ramp_vol = interp(elapsed, (0.0, ALERT_RAMP_TIME), (self.ramp_start_volume, MAX_VOLUME))
            self.current_volume = max(self.current_volume, ramp_vol)

          self.cluster_chime.step()

          rk.keep_time()

          assert stream.active
    finally:
      self.cluster_chime.flush_off()


def main():
  set_core_affinity([0, 1, 2, 3])
  s = Soundd()
  s.soundd_thread()


if __name__ == "__main__":
  main()
