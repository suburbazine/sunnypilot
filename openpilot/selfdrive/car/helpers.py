import capnp
from typing import Any

from openpilot.cereal import custom
from opendbc.car import structs

_FIELDS = '__dataclass_fields__'  # copy of dataclasses._FIELDS

_CarParamsSP = structs.CarParamsSP
_CarStateSP = structs.CarStateSP
_CarControlSP = structs.CarControlSP
_MadsDC = structs.ModularAssistiveDrivingSystem
_LeadDataDC = structs.LeadData
_IcbmDC = structs.IntelligentCruiseButtonManagement

_CAR_STATE_SP_NEW = custom.CarStateSP.new_message
_CAR_PARAMS_SP_NEW = custom.CarParamsSP.new_message

_CAR_STATE_SP_FAST = tuple(getattr(_CarStateSP, _FIELDS).keys()) == ('speedLimit',)
_CAR_PARAMS_SP_FAST = (
  tuple(getattr(_CarParamsSP, _FIELDS).keys()) == (
    'flags', 'safetyParam', 'pcmCruiseSpeed', 'intelligentCruiseButtonManagementAvailable',
    'enableGasInterceptor', 'neuralNetworkLateralControl',
  )
  and tuple(getattr(_CarParamsSP.NeuralNetworkLateralControl, _FIELDS).keys()) == ('model', 'fuzzyFingerprint')
  and tuple(getattr(_CarParamsSP.NeuralNetworkLateralControl.Model, _FIELDS).keys()) == ('path', 'name')
)

_EXPECTED_CC_SP_FIELDS = frozenset(('mads', 'params', 'leadOne', 'leadTwo', 'intelligentCruiseButtonManagement'))
_EXPECTED_MADS_FIELDS = frozenset(('state', 'enabled', 'active', 'available'))
_EXPECTED_LEAD_FIELDS = frozenset((
  'dRel', 'yRel', 'vRel', 'aRel', 'vLead', 'dPath', 'vLat',
  'vLeadK', 'aLeadK', 'fcw', 'status', 'aLeadTau', 'modelProb',
  'radar', 'radarTrackId',
))
_EXPECTED_ICBM_FIELDS = frozenset(('state', 'sendButton', 'vTarget'))


def _build_enum_map(capnp_enum, py_enum_cls) -> dict[int, Any]:
  return {
    raw: getattr(py_enum_cls, name, name)
    for name, raw in capnp_enum.schema.enumerants.items()
    if not name.endswith('DEPRECATED')
  }


_MADS_STATE_MAP = _build_enum_map(
  custom.ModularAssistiveDrivingSystem.ModularAssistiveDrivingSystemState,
  _MadsDC.ModularAssistiveDrivingSystemState,
)
_ICBM_STATE_MAP = _build_enum_map(
  custom.IntelligentCruiseButtonManagement.IntelligentCruiseButtonManagementState,
  _IcbmDC.IntelligentCruiseButtonManagementState,
)
_SEND_BTN_MAP = _build_enum_map(
  custom.IntelligentCruiseButtonManagement.SendButtonState,
  _IcbmDC.SendButtonState,
)

# Cached pycapnp Field descriptors (populated lazily on first pycapnp call)
_cs_sp_speed_limit_f = None
_cc_sp_mode = 0  # 0=uninitialized, 1=fast cached fields, -1=generic to_dict fallback
_cc_sp_fields = None
_mads_fields = None
_lead_fields = None
_icbm_fields = None


def is_dataclass(obj):
  """Similar to dataclasses.is_dataclass without instance type check checking"""
  return hasattr(obj, _FIELDS)


def _asdictref_inner(obj) -> dict[str, Any] | Any:
  if is_dataclass(obj):
    ret = {}
    for field in getattr(obj, _FIELDS):  # similar to dataclasses.fields()
      ret[field] = _asdictref_inner(getattr(obj, field))
    return ret
  elif isinstance(obj, (tuple, list)):
    return type(obj)(_asdictref_inner(v) for v in obj)
  else:
    return obj


def asdictref(obj) -> dict[str, Any]:
  """
  Similar to dataclasses.asdict without recursive type checking and copy.deepcopy
  Note that the resulting dict will contain references to the original struct as a result
  """
  if not is_dataclass(obj):
    raise TypeError("asdictref() should be called on dataclass instances")

  return _asdictref_inner(obj)


def convert_to_capnp(struct: structs.CarParamsSP | structs.CarStateSP) -> capnp.lib.capnp._DynamicStructBuilder:
  global _cs_sp_speed_limit_f

  if isinstance(struct, _CarStateSP):
    if _CAR_STATE_SP_FAST:
      msg = _CAR_STATE_SP_NEW()
      f = _cs_sp_speed_limit_f
      if f is None and hasattr(msg, '_set_by_field'):
        f = msg.schema.fields['speedLimit']
        _cs_sp_speed_limit_f = f
      if f is not None:
        msg._set_by_field(f, struct.speedLimit)
      else:
        msg.speedLimit = struct.speedLimit
      return msg
    return _CAR_STATE_SP_NEW(**asdictref(struct))

  if isinstance(struct, _CarParamsSP):
    if _CAR_PARAMS_SP_FAST:
      msg = _CAR_PARAMS_SP_NEW()
      msg.flags = struct.flags
      msg.safetyParam = struct.safetyParam
      msg.pcmCruiseSpeed = struct.pcmCruiseSpeed
      msg.intelligentCruiseButtonManagementAvailable = struct.intelligentCruiseButtonManagementAvailable
      msg.enableGasInterceptor = struct.enableGasInterceptor
      nnlc = struct.neuralNetworkLateralControl
      msg_nnlc = msg.neuralNetworkLateralControl
      msg_nnlc.fuzzyFingerprint = nnlc.fuzzyFingerprint
      msg_model = msg_nnlc.model
      msg_model.path = nnlc.model.path
      msg_model.name = nnlc.model.name
      return msg
    return _CAR_PARAMS_SP_NEW(**asdictref(struct))

  raise ValueError(f"Unsupported struct type: {type(struct)}")
