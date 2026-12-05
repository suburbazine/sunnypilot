#!/usr/bin/env python3
"""
Offline Voice Controller for Mando ECS (`ecs_voiced`).

Subscribes directly to `micd`'s `rawAudioData` (16 kHz, 16-bit mono PCM) over cereal —
zero ALSA contention, 100% offline using grammar-constrained Vosk on ARM64 at low CPU priority.

Supported wake phrase: "Suspension <command>"
Examples:
  - "Suspension max comfort" / "Suspension comfort"
  - "Suspension adaptive GT" / "Suspension canyon" / "Suspension track" / "Suspension stock"
  - "Suspension auto" / "Suspension pause" / "Suspension resume"
  - "Suspension stiffer" / "Suspension much stiffer" / "Suspension softer" / "Suspension slightly softer"
  - "Suspension stiffer front" / "Suspension softer rear" / "Suspension stiffer rebound" / "Suspension softer compression"
  - "Suspension less roll" / "Suspension less dive" / "Suspension less squat" / "Suspension less bounce"
  - "Suspension reset"
"""
from __future__ import annotations

import json
import os
import sys
import time

VOICE_ENV_DIR = "/data/ecs_voice_env"
VOICE_MODEL_DIR = "/data/ecs_voice_models/vosk-model-small-en-us-0.15"
WAKE_WINDOW_S = 4.5
COMMAND_COOLDOWN_S = 1.2
SAMPLE_RATE = 16000

if os.path.isdir(VOICE_ENV_DIR) and VOICE_ENV_DIR not in sys.path:
  sys.path.insert(0, VOICE_ENV_DIR)

from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP
from openpilot.cereal import custom, messaging
from openpilot.common.params import Params
from openpilot.common.realtime import set_core_affinity
from openpilot.common.swaglog import cloudlog
from openpilot.sunnypilot.mando_ecs.can_bridge import send_ecs_command, send_ecs_sound_clip, send_ecs_ui_toast
from openpilot.sunnypilot.mando_ecs.protocol import VOICE_GRAMMAR_WORDS, VoiceBandGate, VoiceCommand, parse_voice_command


class EcsVoiceDaemon:
  def __init__(self, params: Params | None = None):
    self.params = params or Params()
    self.armed_until = 0.0
    self.armed_utterance = False
    self.last_cmd_t = 0.0
    self.last_cmd_key = ""

  def _arm_wake(self, now_s: float) -> None:
    self.armed_until = now_s + WAKE_WINDOW_S
    self.armed_utterance = True
    send_ecs_sound_clip("wake")
    send_ecs_ui_toast("SUSPENSION", "Listening for command...", state="listening", duration_s=WAKE_WINDOW_S)

  def _is_enabled(self) -> bool:
    if not self.params.get_bool("MandoEcsEnabled") or not self.params.get_bool("MandoEcsVoiceEnabled"):
      return False
    raw_sp = self.params.get("CarParamsSP")
    if raw_sp:
      try:
        with custom.CarParamsSP.from_bytes(raw_sp) as cp_sp:
          return bool(cp_sp.flags & HyundaiFlagsSP.MANDO_ECS.value)
      except Exception:
        return False
    return True

  def process_transcript(self, text: str, now_s: float, finalized_utterance: bool = False) -> VoiceCommand | None:
    if not text or not text.strip():
      if finalized_utterance and now_s > self.armed_until:
        self.armed_utterance = False
      return None
    is_armed = (now_s <= self.armed_until) or (finalized_utterance and self.armed_utterance)
    require_wake = not is_armed
    cmd = parse_voice_command(text, require_wake=require_wake)
    if finalized_utterance and now_s > self.armed_until:
      self.armed_utterance = False
    if cmd is None:
      return None

    if cmd.kind == "wake_only":
      self._arm_wake(now_s)
      cloudlog.info("ecs_voiced: wake word detected, armed for command")
      return cmd

    cmd_key = f"{cmd.kind}:{cmd.mode}:{sorted(cmd.trim_delta.items())}"
    if cmd_key == self.last_cmd_key and (now_s - self.last_cmd_t) < COMMAND_COOLDOWN_S:
      return None

    self.armed_until = 0.0
    self.armed_utterance = False
    self.last_cmd_t = now_s
    self.last_cmd_key = cmd_key
    payload = {
      "kind": cmd.kind,
      "mode": cmd.mode.value if cmd.mode is not None else "",
      "trim_delta": cmd.trim_delta,
      "sound_clip": cmd.sound_clip,
      "summary": cmd.summary,
    }
    delivered = send_ecs_command(payload)
    if delivered:
      cloudlog.info(f"ecs_voiced: dispatched '{text}' -> {cmd.summary}")
    else:
      cloudlog.warning(f"ecs_voiced: mando_ecsd offline, could not dispatch '{text}' -> {cmd.summary}")
      send_ecs_ui_toast("ECS OFFLINE", cmd.summary, state="error", duration_s=3.0)
    return cmd

  def run(self) -> None:
    set_core_affinity([0, 1, 2, 3])
    try:
      os.nice(15)
    except Exception:
      pass

    # Wait briefly for CarParamsSP to settle onroad
    time.sleep(2.0)
    if not self._is_enabled():
      cloudlog.info("ecs_voiced: disabled or Mando ECS not active, idling")
      while True:
        time.sleep(5.0)

    if not os.path.isdir(VOICE_MODEL_DIR):
      cloudlog.warning(f"ecs_voiced: offline model missing at {VOICE_MODEL_DIR}, idling")
      while True:
        time.sleep(10.0)

    try:
      import vosk  # type: ignore[import-not-found]
      vosk.SetLogLevel(-1)
      model = vosk.Model(VOICE_MODEL_DIR)
      rec = vosk.KaldiRecognizer(model, SAMPLE_RATE, json.dumps(list(VOICE_GRAMMAR_WORDS)))
      rec.SetWords(False)
    except Exception as e:
      cloudlog.warning(f"ecs_voiced: failed to initialize Vosk ({e}), idling")
      while True:
        time.sleep(10.0)

    audio_sock = messaging.sub_sock("rawAudioData", timeout=100)
    gate = VoiceBandGate(sample_rate=SAMPLE_RATE)
    cloudlog.info("ecs_voiced: offline voice listener active (300-3400Hz VAD + wake word 'suspension')")

    while True:
      msgs = messaging.drain_sock(audio_sock, wait_for_one=True)
      now_s = time.monotonic()
      for m in msgs:
        raw_data = m.rawAudioData.data
        pcm = raw_data if type(raw_data) is bytes else bytes(raw_data)
        if not pcm:
          continue
        armed = now_s <= self.armed_until
        chunks, should_finalize = gate.process(pcm, now_s, force_open=armed)
        for chunk in chunks:
          if rec.AcceptWaveform(chunk):
            try:
              text = json.loads(rec.Result()).get("text", "")
            except Exception:
              text = ""
            if text:
              self.process_transcript(text, now_s)
          elif now_s > self.armed_until:
            try:
              partial = json.loads(rec.PartialResult()).get("partial", "").strip()
            except Exception:
              partial = ""
            partial_words = [w for w in partial.split() if w != "[unk]"]
            if partial_words == ["suspension"]:
              self._arm_wake(now_s)
        if should_finalize:
          try:
            text = json.loads(rec.FinalResult()).get("text", "")
          except Exception:
            text = ""
          self.process_transcript(text, now_s, finalized_utterance=True)


def main() -> None:
  daemon = EcsVoiceDaemon()
  daemon.run()


if __name__ == "__main__":
  main()
