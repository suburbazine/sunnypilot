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

    # Unsolicited 0x675 ACK (when device has no TX in flight) also detects external tuner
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

  def test_can_bridge_ecs_frame_validation(self):
    from openpilot.sunnypilot.mando_ecs.can_bridge import EcsCanTxReceiver, _FRAME_STRUCT

    # Instantiate decoder without requiring AF_UNIX socket on Windows
    rx = object.__new__(EcsCanTxReceiver)

    # Valid 8-byte 0x670..0x674 frames on bus 0 pass
    for addr in (0x670, 0x671, 0x672, 0x673, 0x674):
      payload = b"\x11" * 8
      self.assertEqual(rx._decode_frame(_FRAME_STRUCT.pack(addr, 0, payload)), (addr, payload, 0))

    # Wrong bus, non-ECS address, or wrong payload size are rejected
    self.assertIsNone(rx._decode_frame(_FRAME_STRUCT.pack(0x670, 2, b"\x11" * 8)))
    self.assertIsNone(rx._decode_frame(_FRAME_STRUCT.pack(0x675, 0, b"\x11" * 8)))
    self.assertIsNone(rx._decode_frame(_FRAME_STRUCT.pack(0x340, 0, b"\x00" * 8)))
    self.assertIsNone(rx._decode_frame(b"\x70\x06\x00\x11\x11"))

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


if __name__ == "__main__":
  unittest.main()
