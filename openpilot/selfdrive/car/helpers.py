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


def _remove_deprecated(s: dict) -> dict:
  return {k: v for k, v in s.items() if not k.endswith('DEPRECATED')}


def _convert_carControlSP_generic(struct: capnp.lib.capnp._DynamicStructReader) -> structs.CarControlSP:
  struct_dict = struct.to_dict()
  struct_dataclass = _CarControlSP(**_remove_deprecated(struct_dict))
  struct_dataclass.mads = _MadsDC(**_remove_deprecated(struct_dict.get('mads', {})))
  struct_dataclass.leadOne = _LeadDataDC(**_remove_deprecated(struct_dict.get('leadOne', {})))
  struct_dataclass.leadTwo = _LeadDataDC(**_remove_deprecated(struct_dict.get('leadTwo', {})))
  struct_dataclass.intelligentCruiseButtonManagement = _IcbmDC(
    **_remove_deprecated(struct_dict.get('intelligentCruiseButtonManagement', {}))
  )
  return struct_dataclass


def _init_cc_sp_fields(struct) -> int:
  global _cc_sp_mode, _cc_sp_fields, _mads_fields, _lead_fields, _icbm_fields

  top_fields = struct.schema.fields
  top_non_dep = frozenset(k for k in top_fields if not k.endswith('DEPRECATED'))
  if top_non_dep != _EXPECTED_CC_SP_FIELDS:
    _cc_sp_mode = -1
    return -1

  mads_f = top_fields['mads']
  params_f = top_fields['params']
  lead_one_f = top_fields['leadOne']
  lead_two_f = top_fields['leadTwo']
  icbm_f = top_fields['intelligentCruiseButtonManagement']

  mads_schema_fields = struct._get_by_field(mads_f).schema.fields
  lead_schema_fields = struct._get_by_field(lead_one_f).schema.fields
  icbm_schema_fields = struct._get_by_field(icbm_f).schema.fields

  if (
    frozenset(k for k in mads_schema_fields if not k.endswith('DEPRECATED')) != _EXPECTED_MADS_FIELDS
    or frozenset(k for k in lead_schema_fields if not k.endswith('DEPRECATED')) != _EXPECTED_LEAD_FIELDS
    or frozenset(k for k in icbm_schema_fields if not k.endswith('DEPRECATED')) != _EXPECTED_ICBM_FIELDS
  ):
    _cc_sp_mode = -1
    return -1

  _cc_sp_fields = (mads_f, params_f, lead_one_f, lead_two_f, icbm_f)
  _mads_fields = (
    mads_schema_fields['state'],
    mads_schema_fields['enabled'],
    mads_schema_fields['active'],
    mads_schema_fields['available'],
  )
  _lead_fields = (
    lead_schema_fields['dRel'],
    lead_schema_fields['yRel'],
    lead_schema_fields['vRel'],
    lead_schema_fields['aRel'],
    lead_schema_fields['vLead'],
    lead_schema_fields['dPath'],
    lead_schema_fields['vLat'],
    lead_schema_fields['vLeadK'],
    lead_schema_fields['aLeadK'],
    lead_schema_fields['fcw'],
    lead_schema_fields['status'],
    lead_schema_fields['aLeadTau'],
    lead_schema_fields['modelProb'],
    lead_schema_fields['radar'],
    lead_schema_fields['radarTrackId'],
  )
  _icbm_fields = (
    icbm_schema_fields['state'],
    icbm_schema_fields['sendButton'],
    icbm_schema_fields['vTarget'],
  )
  _cc_sp_mode = 1
  return 1


def _enum_from_attr(val, enum_map: dict[int, Any]):
  raw = getattr(val, 'raw', None)
  if raw is not None:
    res = enum_map.get(raw)
    if res is not None:
      return res
  return str(val)


def convert_carControlSP(struct: capnp.lib.capnp._DynamicStructReader) -> structs.CarControlSP:
  mode = _cc_sp_mode
  if hasattr(struct, '_get_by_field'):
    if mode == 0:
      mode = _init_cc_sp_fields(struct)
    if mode == 1:
      get_top = struct._get_by_field
      mads_f, params_f, lead_one_f, lead_two_f, icbm_f = _cc_sp_fields

      mads = get_top(mads_f)
      get_mads = mads._get_by_field
      ms_f, me_f, ma_f, mav_f = _mads_fields
      ms_val = get_mads(ms_f)
      mads_state = _MADS_STATE_MAP.get(ms_val.raw)
      if mads_state is None:
        mads_state = str(ms_val)
      mads_dc = _MadsDC(mads_state, get_mads(me_f), get_mads(ma_f), get_mads(mav_f))

      raw_params = get_top(params_f)
      params = [p.to_dict() for p in raw_params] if len(raw_params) else []

      (l_drel, l_yrel, l_vrel, l_arel, l_vlead, l_dpath, l_vlat,
       l_vleadk, l_aleadk, l_fcw, l_status, l_tau, l_prob, l_radar, l_tid) = _lead_fields

      l1 = get_top(lead_one_f)
      g1 = l1._get_by_field
      lead_one_dc = _LeadDataDC(
        g1(l_drel), g1(l_yrel), g1(l_vrel), g1(l_arel), g1(l_vlead), g1(l_dpath), g1(l_vlat),
        g1(l_vleadk), g1(l_aleadk), g1(l_fcw), g1(l_status), g1(l_tau), g1(l_prob), g1(l_radar), g1(l_tid),
      )

      l2 = get_top(lead_two_f)
      g2 = l2._get_by_field
      lead_two_dc = _LeadDataDC(
        g2(l_drel), g2(l_yrel), g2(l_vrel), g2(l_arel), g2(l_vlead), g2(l_dpath), g2(l_vlat),
        g2(l_vleadk), g2(l_aleadk), g2(l_fcw), g2(l_status), g2(l_tau), g2(l_prob), g2(l_radar), g2(l_tid),
      )

      icbm = get_top(icbm_f)
      get_icbm = icbm._get_by_field
      is_f, ib_f, iv_f = _icbm_fields
      is_val = get_icbm(is_f)
      icbm_state = _ICBM_STATE_MAP.get(is_val.raw)
      if icbm_state is None:
        icbm_state = str(is_val)
      ib_val = get_icbm(ib_f)
      icbm_btn = _SEND_BTN_MAP.get(ib_val.raw)
      if icbm_btn is None:
        icbm_btn = str(ib_val)
      icbm_dc = _IcbmDC(icbm_state, icbm_btn, get_icbm(iv_f))

      return _CarControlSP(mads_dc, params, lead_one_dc, lead_two_dc, icbm_dc)

    return _convert_carControlSP_generic(struct)

  # Direct-attribute fallback for non-pycapnp objects (e.g. unit test mocks)
  mads = struct.mads
  mads_dc = _MadsDC(_enum_from_attr(mads.state, _MADS_STATE_MAP), mads.enabled, mads.active, mads.available)
  raw_params = struct.params
  params = [p.to_dict() if hasattr(p, 'to_dict') else p for p in raw_params] if len(raw_params) else []
  l1 = struct.leadOne
  lead_one_dc = _LeadDataDC(
    l1.dRel, l1.yRel, l1.vRel, l1.aRel, l1.vLead, l1.dPath, l1.vLat,
    l1.vLeadK, l1.aLeadK, l1.fcw, l1.status, l1.aLeadTau, l1.modelProb, l1.radar, l1.radarTrackId,
  )
  l2 = struct.leadTwo
  lead_two_dc = _LeadDataDC(
    l2.dRel, l2.yRel, l2.vRel, l2.aRel, l2.vLead, l2.dPath, l2.vLat,
    l2.vLeadK, l2.aLeadK, l2.fcw, l2.status, l2.aLeadTau, l2.modelProb, l2.radar, l2.radarTrackId,
  )
  icbm = struct.intelligentCruiseButtonManagement
  icbm_dc = _IcbmDC(
    _enum_from_attr(icbm.state, _ICBM_STATE_MAP),
    _enum_from_attr(icbm.sendButton, _SEND_BTN_MAP),
    icbm.vTarget,
  )
  return _CarControlSP(mads_dc, params, lead_one_dc, lead_two_dc, icbm_dc)
