import importlib.util
import unittest

_HAS_CAPNP = importlib.util.find_spec("capnp") is not None

from openpilot.sunnypilot.mando_ecs.protocol import (
  AutoTuneState,
  AutoTuneTargetMode,
  CAN_CAL_RX_ACK_ID,
  CAN_CAL_TX_CMD_ID,
  ContentionMonitor,
  ECS_ADDRESS_MAPS,
  TelemetrySample,
  UserTrimOffsets,
  VoiceBandGate,
  baseline_for_mode,
  build_can_read_burst,
  build_can_write_burst,
  compile_direct_can_ram_entries,
  decode_can_read_reply,
  max_table_delta_pct,
  parse_voice_command,
  pct_to_raw_byte,
  step_telemetry_auto_tune,
  verify_speed_axes_match,
)


class TestMandoEcsProtocol(unittest.TestCase):
  def test_compile_125_sorted_ram_entries(self):
    cal = baseline_for_mode(AutoTuneTargetMode.MAX_COMFORT)
    entries = compile_direct_can_ram_entries(cal)
    self.assertEqual(len(entries), 125)
    self.assertEqual(entries[0][0], 0x31E0)
    self.assertEqual(entries[-1][0], 0x5777)
    for i in range(1, len(entries)):
      self.assertGreater(entries[i][0], entries[i - 1][0])
    # Speed axes match CK 18425 exact breakpoints
    ram_map = dict(entries)
    self.assertTrue(verify_speed_axes_match(ram_map, ECS_ADDRESS_MAPS["CK 18425"]))
    # Mutating a speed breakpoint must fail read-only verification
    bad_map = dict(ram_map)
    bad_map[0x33D0] = 99
    self.assertFalse(verify_speed_axes_match(bad_map, ECS_ADDRESS_MAPS["CK 18425"]))

  def test_direct_can_write_and_read_roundtrip_simulated_ecu(self):
    cal = baseline_for_mode(AutoTuneTargetMode.CANYON)
    entries = compile_direct_can_ram_entries(cal)
    ecu_ram: dict[int, int] = {}

    # Simulate 8-entry write bursts
    for offset in range(0, len(entries), 8):
      chunk = entries[offset:offset + 8]
      next_b = entries[offset + 8][1] if (offset + 8) < len(entries) else 0x00
      frames = build_can_write_burst(chunk, next_byte_after_chunk=next_b)
      cmd_id, cmd_dat = frames[-1]
      self.assertEqual(cmd_id, CAN_CAL_TX_CMD_ID)
      self.assertEqual(cmd_dat[0], 0x11)
      count = (cmd_dat[1] - 0x20) + 1
      self.assertEqual(count, len(chunk))
      data_by_id = dict(frames[:-1])
      for i in range(count):
        f = data_by_id[0x671 + i // 2]
        off = (i % 2) * 4
        addr = f[off] | (f[off + 1] << 8)
        ecu_ram[addr] = f[off + 2]

    # Simulate 16-address read bursts and decode replies
    all_addrs = [a for a, _ in entries]
    read_back: dict[int, int] = {}
    for offset in range(0, len(all_addrs), 16):
      chunk = all_addrs[offset:offset + 16]
      frames = build_can_read_burst(chunk)
      cmd_id, cmd_dat = frames[-1]
      self.assertEqual(cmd_id, CAN_CAL_TX_CMD_ID)
      self.assertEqual(cmd_dat[0], 0x11)
      count = (cmd_dat[1] - 0x10) + 1
      self.assertEqual(count, len(chunk))
      req_by_id = dict(frames[:-1])
      reply_frames: dict[int, bytes] = {}
      bufs = [bytearray(8) for _ in range(4)]
      for i in range(count):
        f = req_by_id[0x671 + i // 4]
        off = (i % 4) * 2
        addr = f[off] | (f[off + 1] << 8)
        bufs[i // 4][off] = ecu_ram.get(addr, 0)
        bufs[i // 4][off + 1] = ecu_ram.get(addr + 1, 0)
      for k in range(4):
        reply_frames[0x676 + k] = bytes(bufs[k])
      read_back.update(decode_can_read_reply(chunk, reply_frames))

    self.assertEqual(len(read_back), 125)
    for addr, expected in entries:
      self.assertEqual(read_back[addr], expected)
    self.assertEqual(pct_to_raw_byte(24), 0x1E)
    self.assertEqual(pct_to_raw_byte(100), 127)

  def test_autotune_modes_and_user_trims(self):
    # Max Comfort surges rebound on vertical heave, then relaxes smoothly on calm highway
    cal = baseline_for_mode(AutoTuneTargetMode.MAX_COMFORT)
    st = AutoTuneState(target_mode=AutoTuneTargetMode.MAX_COMFORT)
    heave_sample = TelemetrySample(speed_kmh=80.0, vertical_heave_g=0.30, pitch_rate_deg_s=6.0)
    st, cal2, changed = step_telemetry_auto_tune(st, cal, heave_sample, [heave_sample] * 4)
    self.assertTrue(changed)
    self.assertGreater(cal2.ride_front_rebound_pct[3], cal.ride_front_rebound_pct[3])

    # Calm recovery pulls back toward baseline
    calm = TelemetrySample(speed_kmh=80.0, vertical_heave_g=0.01)
    st, cal3, changed_calm = step_telemetry_auto_tune(st, cal2, calm, [calm] * 4)
    self.assertTrue(changed_calm)
    self.assertLess(cal3.ride_front_rebound_pct[3], cal2.ride_front_rebound_pct[3])

    # Live user stiffness trim shifts anchor cleanly
    trims = UserTrimOffsets().add(overall=10, front=5, roll_bias=6)
    trimmed = baseline_for_mode(AutoTuneTargetMode.ADAPTIVE_GT, trims)
    base_gt = baseline_for_mode(AutoTuneTargetMode.ADAPTIVE_GT)
    self.assertGreater(max_table_delta_pct(trimmed, base_gt), 10)
    self.assertEqual(trimmed.ride_front_rebound_pct[0], base_gt.ride_front_rebound_pct[0] + 15)
    self.assertEqual(trimmed.ride_rear_rebound_pct[0], base_gt.ride_rear_rebound_pct[0] + 10)
    self.assertEqual(trimmed.roll_bias_pct, base_gt.roll_bias_pct + 6)

  def test_voice_command_parser(self):
    # Random cabin chatter without wake word is ignored
    self.assertIsNone(parse_voice_command("play track three in the canyon"))
    self.assertIsNone(parse_voice_command("that seat is super comfortable"))

    # Wake word alone arms two-step listening
    w = parse_voice_command("suspension")
    self.assertIsNotNone(w)
    self.assertEqual(w.kind, "wake_only")

    # Modes
    self.assertEqual(parse_voice_command("suspension max comfort").mode, AutoTuneTargetMode.MAX_COMFORT)
    self.assertEqual(parse_voice_command("suspension comfort").mode, AutoTuneTargetMode.MAX_COMFORT)
    self.assertEqual(parse_voice_command("suspension adaptive gt").mode, AutoTuneTargetMode.ADAPTIVE_GT)
    self.assertEqual(parse_voice_command("suspension g t").mode, AutoTuneTargetMode.ADAPTIVE_GT)
    self.assertEqual(parse_voice_command("suspension canyon").mode, AutoTuneTargetMode.CANYON)
    self.assertEqual(parse_voice_command("suspension track").mode, AutoTuneTargetMode.TRACK)
    self.assertEqual(parse_voice_command("suspension stock").mode, AutoTuneTargetMode.STOCK)
    self.assertEqual(parse_voice_command("suspension auto").kind, "auto_long")
    self.assertEqual(parse_voice_command("suspension pause").kind, "pause")
    self.assertEqual(parse_voice_command("suspension resume").kind, "resume")

    # Smart-Tuner stiffness & balance voice trims
    self.assertEqual(parse_voice_command("suspension stiffer").trim_delta, {"overall": 8})
    self.assertEqual(parse_voice_command("suspension much stiffer").trim_delta, {"overall": 15})
    self.assertEqual(parse_voice_command("suspension slightly softer").trim_delta, {"overall": -4})
    self.assertEqual(parse_voice_command("suspension softer front").trim_delta, {"front": -8})
    self.assertEqual(parse_voice_command("suspension stiffer rear").trim_delta, {"rear": 8})
    self.assertEqual(parse_voice_command("suspension stiffer rebound").trim_delta, {"rebound": 8})
    self.assertEqual(parse_voice_command("suspension softer compression").trim_delta, {"comp": -8})
    self.assertEqual(parse_voice_command("suspension less roll").trim_delta, {"roll_bias": 6})
    self.assertEqual(parse_voice_command("suspension less dive").trim_delta, {"dive_bias": 6})
    self.assertEqual(parse_voice_command("suspension less squat").trim_delta, {"squat_bias": 6})
    self.assertEqual(parse_voice_command("suspension less bounce").trim_delta, {"rebound": 8})
    self.assertEqual(parse_voice_command("suspension reset").kind, "reset_trim")

    # Armed second-stage utterance without repeating wake word
    self.assertEqual(parse_voice_command("much softer", require_wake=False).trim_delta, {"overall": -15})

  def test_module_master_contention_and_auto_restart(self):
    mon = ContentionMonitor(quiet_restart_s=15.0)
    # Our own TX echo on src == 128 must NOT trigger contention
    self.assertFalse(mon.observe_can_frame(src=128, addr=0x670, now_s=10.0, own_tx_in_flight=True))
    # Expected 0x675 ACK during our own TX must NOT trigger contention
    self.assertFalse(mon.observe_can_frame(src=0, addr=CAN_CAL_RX_ACK_ID, now_s=10.05, own_tx_in_flight=True))
    self.assertFalse(mon.contended)

    # External Module Master write on src == 0 triggers immediate contention yield
    self.assertTrue(mon.observe_can_frame(src=0, addr=0x670, now_s=20.0, own_tx_in_flight=False))
    self.assertTrue(mon.contended)
    self.assertFalse(mon.update(34.0))  # 14 s < 15 s

    # Repeated Module Master activity extends the quiet timer
    self.assertTrue(mon.observe_can_frame(src=0, addr=0x671, now_s=30.0, own_tx_in_flight=False))
    self.assertFalse(mon.update(44.5))  # 14.5 s since last external frame

    # Once quiet for >= 15 s, auto-restart fires exactly once
    self.assertTrue(mon.update(45.1))
    self.assertFalse(mon.contended)
    self.assertFalse(mon.update(50.0))

    # Unsolicited 0x675 ACK (when C4 has no TX in flight) also detects external tuner
    self.assertTrue(mon.observe_can_frame(src=0, addr=CAN_CAL_RX_ACK_ID, now_s=60.0, own_tx_in_flight=False))
    self.assertTrue(mon.contended)

  def test_voice_band_gate_rejects_rumble_and_flushes_preroll(self):
    import numpy as np
    gate = VoiceBandGate(sample_rate=16000, pre_roll_chunks=4, hangover_s=0.3)
    t = np.arange(800, dtype=np.float32) / 16000.0
    # Strong 100 Hz exhaust/tire rumble (outside 300-3400 Hz voice band) must NOT open gate
    rumble = (2000.0 * np.sin(2.0 * np.pi * 100.0 * t)).astype(np.int16).tobytes()
    for i in range(10):
      chunks, fin = gate.process(rumble, now_s=i * 0.05)
      self.assertEqual(chunks, [])
      self.assertFalse(fin)

    # 1000 Hz speech-band burst opens gate immediately and flushes 4 pre-roll chunks + current chunk = 5
    voice = (1500.0 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.int16).tobytes()
    chunks, fin = gate.process(voice, now_s=1.0)
    self.assertEqual(len(chunks), 5)
    self.assertFalse(fin)
    self.assertTrue(gate.active)

    # Hangover keeps gate open briefly, then closes + requests finalize once speech ends
    chunks, fin = gate.process(rumble, now_s=1.15)
    self.assertEqual(len(chunks), 1)
    self.assertFalse(fin)
    chunks, fin = gate.process(rumble, now_s=1.40)
    self.assertEqual(chunks, [])
    self.assertTrue(fin)
    self.assertFalse(gate.active)

  @unittest.skipUnless(_HAS_CAPNP, "requires capnp/cereal environment")
  def test_post_wake_finalized_utterance_accepted_after_window(self):
    from unittest.mock import patch
    from openpilot.sunnypilot.mando_ecs.ecs_voiced import EcsVoiceDaemon

    class _DummyParams:
      def get_bool(self, k):
        return True
      def get(self, k):
        return None

    daemon = EcsVoiceDaemon(params=_DummyParams())
    with patch("openpilot.sunnypilot.mando_ecs.ecs_voiced.send_ecs_sound_clip") as mock_snd, \
         patch("openpilot.sunnypilot.mando_ecs.ecs_voiced.send_ecs_ui_toast") as mock_toast, \
         patch("openpilot.sunnypilot.mando_ecs.ecs_voiced.send_ecs_command", return_value=True) as mock_cmd:
      # Wake word arms at t=10.0 (window ends at 14.5)
      w = daemon.process_transcript("suspension", now_s=10.0)
      self.assertIsNotNone(w)
      self.assertEqual(w.kind, "wake_only")
      mock_snd.assert_called_with("wake")
      mock_toast.assert_called()

      # Utterance finalizes after hangover at t=15.4 (> armed_until): must still dispatch command!
      c = daemon.process_transcript("track", now_s=15.4, finalized_utterance=True)
      self.assertIsNotNone(c)
      self.assertEqual(c.mode, AutoTuneTargetMode.TRACK)
      mock_cmd.assert_called_once()

      # Subsequent un-woken chatter must be ignored again
      self.assertIsNone(daemon.process_transcript("track", now_s=20.0, finalized_utterance=True))

  @unittest.skipUnless(_HAS_CAPNP, "requires capnp/cereal environment")
  def test_mando_ecsd_handles_gyro_uncalibrated_union(self):
    from types import SimpleNamespace
    import math
    from openpilot.sunnypilot.mando_ecs.mando_ecsd import MandoEcsDaemon

    class _FakeSensorMsg:
      def __init__(self, which_name, vec):
        self._which = which_name
        self._vec = vec
      def which(self):
        return self._which
      @property
      def acceleration(self):
        if self._which != "acceleration":
          raise RuntimeError("union mismatch: acceleration not set")
        return SimpleNamespace(v=self._vec)
      @property
      def gyro(self):
        if self._which != "gyro":
          raise RuntimeError("union mismatch: gyro not set")
        return SimpleNamespace(v=self._vec)
      @property
      def gyroUncalibrated(self):
        if self._which != "gyroUncalibrated":
          raise RuntimeError("union mismatch: gyroUncalibrated not set")
        return SimpleNamespace(v=self._vec)

    class _FakeSubMaster:
      def __init__(self, msgs):
        self._msgs = msgs
        self.updated = {k: (k in msgs) for k in ("accelerometer", "gyroscope", "carState", "carControl")}
        self.seen = {k: (k in msgs) for k in ("accelerometer", "gyroscope", "carState", "carControl")}
      def update(self, timeout=0):
        pass
      def __getitem__(self, k):
        return self._msgs[k]

    daemon = object.__new__(MandoEcsDaemon)
    daemon.gravity_z_lp = 9.80665
    daemon.vert_heave_g = 0.0
    daemon.roll_rate_deg_s = 0.0
    daemon.pitch_rate_deg_s = 0.0
    daemon.yaw_rate_deg_s = 0.0
    daemon.lat_g = 0.0
    daemon.long_g = 0.0
    daemon.brake_psi = 0.0
    daemon.wheel_speeds = [0.0, 0.0, 0.0, 0.0]
    daemon.wheel_ripple_kmh = 0.0
    daemon.rear_slip_pct = 0.0
    daemon.steer_angle_deg = 0.0
    daemon.steer_rate_deg_s = 0.0
    daemon.pedal_pct = 0.0
    daemon.tcs_active = False
    daemon.sm = _FakeSubMaster({
      "accelerometer": _FakeSensorMsg("acceleration", [0.0, 0.0, 9.80665]),
      "gyroscope": _FakeSensorMsg("gyroUncalibrated", [0.1, -0.2, 0.0]),
      "carState": SimpleNamespace(vEgo=10.0, gasPressed=True, espActive=False, deprecated=SimpleNamespace(gas=0.25)),
    })
    sample = daemon._update_imu_and_carstate()
    self.assertAlmostEqual(sample.roll_rate_deg_s, math.degrees(0.1), places=4)
    self.assertAlmostEqual(sample.pitch_rate_deg_s, math.degrees(-0.2), places=4)
    self.assertAlmostEqual(sample.pedal_pct, 25.0, places=4)
    self.assertAlmostEqual(sample.speed_kmh, 36.0, places=4)

  @unittest.skipUnless(_HAS_CAPNP, "requires capnp/cereal environment")
  def test_soundd_ecs_clips_play_at_full_volume(self):
    import numpy as np
    from openpilot.selfdrive.ui.soundd import MAX_VOLUME, Soundd

    s = Soundd()
    self.assertIn("wake", s.ecs_sounds)
    self.assertIn("track", s.ecs_sounds)
    # Wake and spoken clips should be normalized near full scale
    self.assertGreater(float(np.max(np.abs(s.ecs_sounds["wake"]))), 0.90)
    self.assertGreater(float(np.sqrt(np.mean(s.ecs_sounds["track"] ** 2))), 0.18)
    # Even when ambient current_volume is minimal (0.1), ECS clip plays at 100% (MAX_VOLUME)
    s.current_volume = 0.1
    s.ecs_clip_queue.append("wake")
    out = s.get_sound_data(4096)
    expected_peak = float(np.max(np.abs(s.ecs_sounds["wake"][:4096]))) * MAX_VOLUME
    self.assertAlmostEqual(float(np.max(np.abs(out))), expected_peak, places=4)
    self.assertGreater(float(np.max(np.abs(out))), 0.85)

  def test_can_bridge_hda_chime_validation(self):
    import struct
    from openpilot.sunnypilot.mando_ecs.can_bridge import (
      CAN_HDA_CHIME_TX_ID,
      EcsCanTxReceiver,
      HDA_CHIME_FRAME_OFF,
      HDA_CHIME_FRAME_ON,
      _CHIME_FRAME_STRUCT,
      _FRAME_STRUCT,
    )

    # Instantiate decoder without requiring AF_UNIX socket on Windows
    rx_chime_only = object.__new__(EcsCanTxReceiver)
    rx_chime_only.allow_ecs_ram = False
    rx_chime_only.allow_hda_chime = True

    # Valid 4-byte 0x485 ON/OFF frames on bus 0 pass
    self.assertEqual(
      rx_chime_only._decode_frame(_CHIME_FRAME_STRUCT.pack(CAN_HDA_CHIME_TX_ID, 0, HDA_CHIME_FRAME_ON)),
      (0x485, b"\x80\x00\x00\x00", 0),
    )
    self.assertEqual(
      rx_chime_only._decode_frame(_CHIME_FRAME_STRUCT.pack(CAN_HDA_CHIME_TX_ID, 0, HDA_CHIME_FRAME_OFF)),
      (0x485, b"\x00\x00\x00\x00", 0),
    )
    # Any other bit (e.g. HDA icon/LFA icon bits), wrong bus, wrong addr, or wrong DLC is rejected
    self.assertIsNone(rx_chime_only._decode_frame(_CHIME_FRAME_STRUCT.pack(0x485, 0, b"\x01\x00\x00\x00")))
    self.assertIsNone(rx_chime_only._decode_frame(_CHIME_FRAME_STRUCT.pack(0x485, 0, b"\x81\x00\x00\x00")))
    self.assertIsNone(rx_chime_only._decode_frame(_CHIME_FRAME_STRUCT.pack(0x485, 2, HDA_CHIME_FRAME_ON)))
    self.assertIsNone(rx_chime_only._decode_frame(_CHIME_FRAME_STRUCT.pack(0x18F, 0, HDA_CHIME_FRAME_ON)))
    self.assertIsNone(rx_chime_only._decode_frame(struct.pack("<HB8s", 0x485, 0, b"\x80" + b"\x00" * 7)))
    # ECS RAM frame rejected when allow_ecs_ram=False
    self.assertIsNone(rx_chime_only._decode_frame(_FRAME_STRUCT.pack(0x670, 0, b"\x11" + b"\x00" * 7)))

    # Chime frame rejected when allow_hda_chime=False (e.g. SEND_LFA / CANFD cars)
    rx_ecs_only = object.__new__(EcsCanTxReceiver)
    rx_ecs_only.allow_ecs_ram = True
    rx_ecs_only.allow_hda_chime = False
    self.assertIsNone(rx_ecs_only._decode_frame(_CHIME_FRAME_STRUCT.pack(0x485, 0, HDA_CHIME_FRAME_ON)))
    self.assertEqual(
      rx_ecs_only._decode_frame(_FRAME_STRUCT.pack(0x670, 0, b"\x11" + b"\x00" * 7)),
      (0x670, b"\x11" + b"\x00" * 7, 0),
    )

  def test_cluster_chime_patterns_lifecycle_and_safety(self):
    from openpilot.sunnypilot.mando_ecs.cluster_chime import (
      ALERT_DISENGAGE,
      ALERT_ENGAGE,
      ALERT_NONE,
      ALERT_WARNING_IMMEDIATE,
      CLEAR_OFF_TICKS,
      PREEMPT_OFF_TICKS,
      SP_ALERT_PATTERNS,
      ClusterChimeController,
    )

    tx: list[bool] = []
    ctrl = ClusterChimeController(enabled=True, send_fn=lambda active: (tx.append(active), True)[1])

    # Idle emits zero frames
    for _ in range(5):
      self.assertIsNone(ctrl.step())
    self.assertEqual(tx, [])

    # One-shot engage: 4 ON frames + 4 trailing OFF frames, then completely silent
    ctrl.trigger_alert(ALERT_ENGAGE)
    for _ in range(12):
      ctrl.step()
    self.assertEqual(tx, [True] * 4 + [False] * CLEAR_OFF_TICKS)

    # One-shot disengage: 2 chimes, NOT truncated if alert clears early (stop_looping)
    tx.clear()
    ctrl.trigger_alert(ALERT_DISENGAGE)
    ctrl.step()
    ctrl.stop_looping()
    for _ in range(25):
      ctrl.step()
    self.assertEqual(tx, [True] * 4 + [False] * 5 + [True] * 4 + [False] * CLEAR_OFF_TICKS)

    # Preemption mid-ON inserts PREEMPT_OFF_TICKS falling-edge gap before new rising edge
    tx.clear()
    ctrl.trigger_ecs_clip("wake")
    ctrl.step()  # ON tick 1
    ctrl.step()  # ON tick 2
    ctrl.trigger_alert(ALERT_WARNING_IMMEDIATE)
    for _ in range(PREEMPT_OFF_TICKS + 4 + 5 + 4):
      ctrl.step()
    self.assertEqual(
      tx,
      [True] * 2 + [False] * PREEMPT_OFF_TICKS + [True] * 4 + [False] * 5 + [True] * 4,
    )

    # Stopping looping alert mid-ON flushes exactly CLEAR_OFF_TICKS OFF frames, then silence
    tx.clear()
    ctrl.stop_looping()
    for _ in range(10):
      ctrl.step()
    self.assertEqual(tx, [False] * CLEAR_OFF_TICKS)

    # Disabling toggle mid-ON still flushes OFF frames and blocks subsequent triggers
    tx.clear()
    ctrl.trigger_ecs_clip("track")
    ctrl.step()
    ctrl.set_enabled(False)
    for _ in range(10):
      ctrl.step()
    self.assertEqual(tx, [True] + [False] * CLEAR_OFF_TICKS)
    tx.clear()
    ctrl.trigger_alert(ALERT_ENGAGE)
    ctrl.trigger_ecs_clip("wake")
    for _ in range(5):
      self.assertIsNone(ctrl.step())
    self.assertEqual(tx, [])

    # All documented SP alerts (incl. warningImmediateSystem/User + complete) exist in SP_ALERT_PATTERNS
    self.assertEqual(len(SP_ALERT_PATTERNS), 13)
    self.assertNotIn(ALERT_NONE, SP_ALERT_PATTERNS)

  @unittest.skipUnless(_HAS_CAPNP, "requires capnp/cereal environment")
  def test_soundd_cluster_chime_covers_all_sound_list_and_respects_quiet_mode(self):
    from openpilot.selfdrive.ui.soundd import AudibleAlert, Soundd, sound_list
    from openpilot.sunnypilot.mando_ecs.cluster_chime import SP_ALERT_PATTERNS

    # Every single sound_list tone in soundd.py must have an explicit cluster chime pattern
    for alert_enum in sound_list:
      self.assertIn(int(alert_enum), SP_ALERT_PATTERNS, f"Missing cluster chime pattern for {alert_enum}")

    s = Soundd()
    tx: list[bool] = []
    s.cluster_chime._send_fn = lambda active: (tx.append(active), True)[1]
    s.cluster_chime.set_enabled(True)

    # Normal mode: engage triggers cluster chime
    s.enabled = False  # QuietMode disabled
    s.update_alert(AudibleAlert.engage)
    for _ in range(10):
      s.cluster_chime.step()
    self.assertEqual(tx, [True] * 4 + [False] * 4)

    # QuietMode enabled: engage is suppressed, warningImmediate still chimes
    tx.clear()
    s.current_alert = AudibleAlert.none
    s.enabled = True  # QuietMode enabled
    s.update_alert(AudibleAlert.engage)
    for _ in range(6):
      s.cluster_chime.step()
    self.assertEqual(tx, [])

    s.update_alert(AudibleAlert.warningImmediateSystem)
    for _ in range(4):
      s.cluster_chime.step()
    self.assertEqual(tx, [True] * 4)
    s.update_alert(AudibleAlert.none)
    for _ in range(6):
      s.cluster_chime.step()
    self.assertEqual(tx, [True] * 4 + [False] * 4)


if __name__ == "__main__":
  unittest.main()
