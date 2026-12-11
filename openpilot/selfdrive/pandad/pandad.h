#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "common/params.h"
#include "selfdrive/pandad/panda.h"

void pandad_main_thread(std::string serial);

// deprecated devices
static const std::vector<cereal::PandaState::PandaType> SUPPORTED_PANDA_TYPES = {
  cereal::PandaState::PandaType::RED_PANDA,
  cereal::PandaState::PandaType::TRES,
  cereal::PandaState::PandaType::CUATRO,
};

struct DisabledEcu {
  uint32_t addr = 0;
  uint8_t bus = 0;
  int16_t sub_addr = -1;
};


class PandaSafety {
public:
  PandaSafety(Panda *panda) : panda_(panda) {}
  void configureSafetyMode(bool is_onroad);
  bool getOffroadMode();
  bool isConfigured() const { return safety_configured_; }
  bool isWaitingForControls() const { return initialized_ && !safety_configured_ && log_once_; }
  bool hasDisabledEcus() const { return !disabled_ecus_.empty(); }
  void reEnableDisabledEcus(bool fake_send = false);
  void clearDisabledEcus();

private:
  void updateMultiplexingMode();
  std::vector<std::string> fetchCarParams();
  void setSafetyMode(const std::vector<std::string> &params_string);
  void loadDisabledEcus();
  static std::string disabledEcusPath();

  bool initialized_ = false;
  bool log_once_ = false;
  bool safety_configured_ = false;
  bool prev_obd_multiplexing_ = false;
  std::vector<DisabledEcu> disabled_ecus_;
  Panda *panda_;
  Params params_;
};
