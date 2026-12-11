#include "selfdrive/pandad/pandad.h"

#include <unistd.h>

#include <array>
#include <cstdlib>
#include <sstream>

#include "common/hardware/hw.h"
#include "common/swaglog.h"
#include "common/timing.h"
#include "common/util.h"
#include "openpilot/cereal/messaging/messaging.h"

namespace {

bool isValidUdsDiagAddr(uint32_t addr) {
  return ((addr & 0x1FFFFF00U) == 0x700U) ||
         ((addr & 0x1FFFFF00U) == 0x600U) ||
         ((addr & 0x1FFF00FFU) == 0x18DA00F1U);
}

uint32_t getUdsRxAddr(uint32_t tx_addr) {
  if (tx_addr < 0x800U) {
    return tx_addr + 0x8U;
  }
  return (tx_addr & 0xFFFF0000U) | ((tx_addr & 0xFFU) << 8U) | ((tx_addr >> 8U) & 0xFFU);
}

void sendSingleCanFrame(Panda *panda, uint32_t addr, uint8_t bus, const std::array<uint8_t, 8> &payload) {
  MessageBuilder msg;
  auto evt = msg.initEvent();
  auto sendcan = evt.initSendcan(1);
  sendcan[0].setAddress(addr);
  sendcan[0].setDat(kj::arrayPtr(payload.data(), payload.size()));
  sendcan[0].setSrc(bus);
  panda->can_send(sendcan.asReader());
}

}  // namespace

std::string PandaSafety::disabledEcusPath() {
#ifdef __APPLE__
  const std::string shm_root = "/tmp";
#else
  const std::string shm_root = "/dev/shm";
#endif
  return shm_root + "/openpilot_disabled_ecus" + Path::openpilot_prefix();
}

void PandaSafety::loadDisabledEcus() {
  disabled_ecus_.clear();
  std::string content = util::read_file(disabledEcusPath());
  if (content.empty()) {
    return;
  }

  std::istringstream iss(content);
  std::string line;
  while (std::getline(iss, line)) {
    line = util::strip(line);
    if (line.empty()) {
      continue;
    }
    std::vector<std::string> parts;
    std::stringstream ls(line);
    std::string tok;
    while (std::getline(ls, tok, ':')) {
      parts.push_back(util::strip(tok));
    }
    if (parts.size() < 2 || parts.size() > 3) {
      continue;
    }
    char *end1 = nullptr;
    char *end2 = nullptr;
    unsigned long addr = std::strtoul(parts[0].c_str(), &end1, 0);
    unsigned long bus = std::strtoul(parts[1].c_str(), &end2, 0);
    if (end1 == parts[0].c_str() || *end1 != '\0' || end2 == parts[1].c_str() || *end2 != '\0') {
      continue;
    }
    int16_t sub_addr = -1;
    if (parts.size() == 3) {
      char *end3 = nullptr;
      unsigned long sa = std::strtoul(parts[2].c_str(), &end3, 0);
      if (end3 == parts[2].c_str() || *end3 != '\0' || sa > 0xFFUL) {
        continue;
      }
      sub_addr = static_cast<int16_t>(sa);
    }
    if (!isValidUdsDiagAddr(static_cast<uint32_t>(addr)) || bus > 2UL) {
      LOGW("Ignoring invalid disabled ECU entry: %s", line.c_str());
      continue;
    }
    disabled_ecus_.push_back(DisabledEcu{static_cast<uint32_t>(addr), static_cast<uint8_t>(bus), sub_addr});
  }
  if (!disabled_ecus_.empty()) {
    LOGW("Loaded %zu disabled ECU(s) for graceful shutdown handback", disabled_ecus_.size());
  }
}

void PandaSafety::clearDisabledEcus() {
  disabled_ecus_.clear();
  ::unlink(disabledEcusPath().c_str());
}

void PandaSafety::reEnableDisabledEcus(bool fake_send) {
  if (disabled_ecus_.empty()) {
    return;
  }
  if (fake_send) {
    clearDisabledEcus();
    return;
  }

  auto health_opt = panda_->get_state();
  if (!health_opt) {
    clearDisabledEcus();
    return;
  }

  const health_t &health = *health_opt;
  const bool ignition_hw = (health.flags_pkt & (HEALTH_FLAG_IGNITION_LINE | HEALTH_FLAG_IGNITION_CAN)) != 0U;
  if (!ignition_hw) {
    clearDisabledEcus();
    return;
  }

  const bool controls_allowed_long = ((health.flags_pkt & HEALTH_FLAG_CONTROLS_ALLOWED) != 0U) ||
                                     (((health.controls_allowed_sp_pkt >> 1) & 1U) != 0U);
  if (controls_allowed_long) {
    LOGW("Skipping graceful ECU re-enable while longitudinal controls are allowed");
    clearDisabledEcus();
    return;
  }

  if (health.safety_mode_pkt == static_cast<uint8_t>(cereal::CarParams::SafetyModel::NO_OUTPUT) ||
      health.safety_mode_pkt == static_cast<uint8_t>(cereal::CarParams::SafetyModel::SILENT)) {
    clearDisabledEcus();
    return;
  }

  const double t0 = millis_since_boot();
  // ELM327 with param=1 closes the intercept relay, keeps CAN_MODE_NORMAL, and permits UDS 0x7xx TX
  // with zero check_relay entries so stock radar frames resuming on Bus 0 never latch RELAY_MALFUNCTION.
  panda_->set_safety_model(cereal::CarParams::SafetyModel::ELM327, 1U);
  util::sleep_for(2);

  auto send_reenable_pair = [&]() {
    for (const auto &ecu : disabled_ecus_) {
      std::array<uint8_t, 8> com_cont{};
      if (ecu.sub_addr < 0) {
        com_cont = {0x03, 0x28, 0x80, 0x01, 0x00, 0x00, 0x00, 0x00};
      } else {
        com_cont = {static_cast<uint8_t>(ecu.sub_addr), 0x03, 0x28, 0x80, 0x01, 0x00, 0x00, 0x00};
      }
      sendSingleCanFrame(panda_, ecu.addr, ecu.bus, com_cont);
    }
    util::sleep_for(10);
    for (const auto &ecu : disabled_ecus_) {
      std::array<uint8_t, 8> default_sess{};
      if (ecu.sub_addr < 0) {
        default_sess = {0x02, 0x10, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00};
      } else {
        default_sess = {static_cast<uint8_t>(ecu.sub_addr), 0x02, 0x10, 0x01, 0x00, 0x00, 0x00, 0x00};
      }
      sendSingleCanFrame(panda_, ecu.addr, ecu.bus, default_sess);
    }
  };

  std::vector<can_frame> rx_frames;
  // Drain pre-existing buffered CAN frames before sending UDS re-enable
  panda_->can_receive(rx_frames);
  send_reenable_pair();

  std::vector<bool> acked(disabled_ecus_.size(), false);
  bool expect_scc12 = false;
  for (const auto &ecu : disabled_ecus_) {
    if (ecu.addr == 0x7D0U && ecu.bus == 0U) {
      expect_scc12 = true;
    }
  }
  bool saw_scc12 = false;
  bool retried = false;

  while ((millis_since_boot() - t0) < 85.0) {
    rx_frames.clear();
    panda_->can_receive(rx_frames);
    for (const auto &frame : rx_frames) {
      if (expect_scc12 && frame.src == 0 && frame.address == 0x421) {
        saw_scc12 = true;
      }
      for (size_t i = 0; i < disabled_ecus_.size(); ++i) {
        if (acked[i]) continue;
        const auto &ecu = disabled_ecus_[i];
        if (frame.src != static_cast<long>(ecu.bus) || frame.address != static_cast<long>(getUdsRxAddr(ecu.addr))) {
          continue;
        }
        const size_t offset = (ecu.sub_addr >= 0) ? 1U : 0U;
        if (frame.dat.size() < offset + 3U) continue;
        if (ecu.sub_addr >= 0 && static_cast<uint8_t>(frame.dat[0]) != static_cast<uint8_t>(ecu.sub_addr)) {
          continue;
        }
        const uint8_t pci = static_cast<uint8_t>(frame.dat[offset]);
        if ((pci >> 4U) == 0U && (pci & 0x0FU) >= 2U &&
            static_cast<uint8_t>(frame.dat[offset + 1U]) == 0x50U &&
            static_cast<uint8_t>(frame.dat[offset + 2U]) == 0x01U) {
          acked[i] = true;
        }
      }
    }

    size_t ack_cnt = 0;
    for (bool a : acked) {
      if (a) ack_cnt++;
    }
    const bool all_acked = (ack_cnt == disabled_ecus_.size());
    if ((all_acked && (!expect_scc12 || saw_scc12)) ||
        (expect_scc12 && saw_scc12 && (millis_since_boot() - t0) >= 20.0)) {
      break;
    }

    if (!retried && (millis_since_boot() - t0) >= 38.0 && !all_acked && !saw_scc12) {
      retried = true;
      send_reenable_pair();
    }
    util::sleep_for(5);
  }

  size_t ack_cnt = 0;
  for (bool a : acked) {
    if (a) ack_cnt++;
  }
  LOGW("Gracefully re-enabled %zu ECU(s) in %.1f ms (uds_ack=%zu/%zu, scc12_resumed=%d, retried=%d)",
       disabled_ecus_.size(), millis_since_boot() - t0, ack_cnt, disabled_ecus_.size(),
       static_cast<int>(saw_scc12), static_cast<int>(retried));

  clearDisabledEcus();
}

void PandaSafety::configureSafetyMode(bool is_onroad) {
  if (is_onroad && !safety_configured_) {
    updateMultiplexingMode();

    auto car_params = fetchCarParams();
    if (!car_params.empty()) {
      LOGW("got %lu bytes CarParams", car_params[0].size());
      LOGW("got %lu bytes CarParamsSP", car_params[1].size());
      setSafetyMode(car_params);
      loadDisabledEcus();
      safety_configured_ = true;
    }
  } else if (!is_onroad) {
    initialized_ = false;
    safety_configured_ = false;
    log_once_ = false;
    clearDisabledEcus();
  }
}

void PandaSafety::updateMultiplexingMode() {
  // Initialize to ELM327 without OBD multiplexing for initial fingerprinting
  if (!initialized_) {
    prev_obd_multiplexing_ = false;
    panda_->set_safety_model(cereal::CarParams::SafetyModel::ELM327, 1U);
    initialized_ = true;
  }

  // Switch between multiplexing modes based on the OBD multiplexing request
  bool obd_multiplexing_requested = params_.getBool("ObdMultiplexingEnabled");
  if (obd_multiplexing_requested != prev_obd_multiplexing_) {
    const uint16_t safety_param = obd_multiplexing_requested ? 0U : 1U;
    panda_->set_safety_model(cereal::CarParams::SafetyModel::ELM327, safety_param);
    prev_obd_multiplexing_ = obd_multiplexing_requested;
    params_.putBool("ObdMultiplexingChanged", true);
  }
}

// TODO-SP: Use structs instead of vector
std::vector<std::string> PandaSafety::fetchCarParams() {
  if (!params_.getBool("FirmwareQueryDone")) {
    return {};
  }

  if (!log_once_) {
    LOGW("Finished FW query, Waiting for params to set safety model");
    log_once_ = true;
  }

  if (!params_.getBool("ControlsReady")) {
    return {};
  }

  std::string car_params = params_.get("CarParams");
  std::string car_params_sp = params_.get("CarParamsSP");
  if (car_params.empty() || car_params_sp.empty()) {
    return {};
  }
  return {car_params, car_params_sp};
}

// TODO-SP: Use structs instead of vector
void PandaSafety::setSafetyMode(const std::vector<std::string> &params_string) {
  AlignedBuffer aligned_buf;
  AlignedBuffer aligned_buf_sp;

  capnp::FlatArrayMessageReader cmsg(aligned_buf.align(params_string[0].data(), params_string[0].size()));
  cereal::CarParams::Reader car_params = cmsg.getRoot<cereal::CarParams>();

  capnp::FlatArrayMessageReader cmsg_sp(aligned_buf_sp.align(params_string[1].data(), params_string[1].size()));
  cereal::CarParamsSP::Reader car_params_sp = cmsg_sp.getRoot<cereal::CarParamsSP>();

  auto safety_configs = car_params.getSafetyConfigs();
  uint16_t alternative_experience = car_params.getAlternativeExperience();
  uint16_t safety_param_sp = car_params_sp.getSafetyParam();

  cereal::CarParams::SafetyModel safety_model = safety_configs[0].getSafetyModel();
  uint16_t safety_param = safety_configs[0].getSafetyParam();

  LOGW("setting safety model: %d, param: %d, alternative experience: %d, param_sp: %d", (int)safety_model, safety_param, alternative_experience, safety_param_sp);
  panda_->set_alternative_experience(alternative_experience, safety_param_sp);
  panda_->set_safety_model(safety_model, safety_param);
}

bool PandaSafety::getOffroadMode() {
  auto offroad_mode = params_.getBool("OffroadMode");
  return offroad_mode;
}
