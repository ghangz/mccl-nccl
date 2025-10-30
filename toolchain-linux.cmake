
if (DEFINED ENV{MACA_PATH})
  set(mxcc_bin "$ENV{MACA_PATH}/mxgpu_llvm/bin")
else()
  set(MACA_PATH "/opt/maca/" CACHE PATH "Path to the MACA installation.")
  set(mxcc_bin "/opt/maca/mxgpu_llvm/bin")
endif()

if (NOT DEFINED ENV{CXX})
  set(CMAKE_CXX_COMPILER "${mxcc_bin}/mxcc" CACHE PATH "Path to the C++ compiler")
else()
  set(CMAKE_CXX_COMPILER "$ENV{CXX}" CACHE PATH "Path to the C++ compiler")
endif()

if (NOT DEFINED ENV{CC})
  set(CMAKE_C_COMPILER "${mxcc_bin}/mxcc" CACHE PATH "Path to the C compiler")
else()
  set(CMAKE_C_COMPILER "$ENV{CC}" CACHE PATH "Path to the C compiler")
endif()
