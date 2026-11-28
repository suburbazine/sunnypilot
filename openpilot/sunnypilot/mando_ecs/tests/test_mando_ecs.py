import unittest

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


if __name__ == "__main__":
  unittest.main()
