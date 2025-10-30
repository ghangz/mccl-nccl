#include "mccl.h"
#include "nvtx.h"

static constexpr const nvtxPayloadEnum_t NvtxEnumRedSchema[] = {
  {"Sum", mcclSum},
  {"Product", mcclProd},
  {"Max", mcclMax},
  {"Min", mcclMin},
  {"Avg", mcclAvg}
};

// Must be called before the first call to any reduction operation.
void initNvtxRegisteredEnums() {
#ifndef NVTX_NO_IMPL
  // Register schemas and strings
  constexpr const nvtxPayloadEnumAttr_t eAttr {
    .fieldMask = NVTX_PAYLOAD_ENUM_ATTR_ENTRIES | NVTX_PAYLOAD_ENUM_ATTR_NUM_ENTRIES |
      NVTX_PAYLOAD_ENUM_ATTR_SIZE | NVTX_PAYLOAD_ENUM_ATTR_SCHEMA_ID,
    .name = NULL,
    .entries = NvtxEnumRedSchema,
    .numEntries = std::extent<decltype(NvtxEnumRedSchema)>::value,
    .sizeOfEnum = sizeof(mcclRedOp_t),
    .schemaId = NVTX_PAYLOAD_ENTRY_NCCL_REDOP
  };

  nvtxPayloadEnumRegister(nvtx3::domain::get<mccl_domain>(), &eAttr);
#endif
}
