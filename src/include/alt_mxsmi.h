/*************************************************************************
 * Copyright (c) 2024 MetaX CO., Inc. All rights reserved.
 * Modifications Copyright (c) MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef __ALT_MXSMI_H__
#define __ALT_MXSMI_H__

/*
** This is a light-weight implementation of the RSMI functionality used in MCCL
** The code is based on the actual mx_smi_library code, but extracted to contain only
** the bits actually required by MCCL.
*/

#include <stdio.h>
#include <dirent.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>

#include <iostream>
#include <fstream>
#include <sstream>
#include <cstring>
#include <map>
#include <cassert>
#include <algorithm>
#include <iomanip>

/**
 ** This is an exact copy of the IO Link types from maca_smi.h
 ** These definitions are required since we do not know whether the
 ** code will also be compiled such that it includes the maca_smi.h
 ** file or not. The values have to be identical however
 */
typedef enum _MXSMI_IO_LINK_TYPE {
  MXSMI_IOLINK_TYPE_UNDEFINED      = 0,          //!< unknown type.
  MXSMI_IOLINK_TYPE_PCIEXPRESS,                  //!< PCI Express
  MXSMI_IOLINK_TYPE_METAXLINK,                   //!< METAXLINK
  MXSMI_IOLINK_TYPE_NUMIOLINKTYPES,              //!< Number of IO Link types
  MXSMI_IOLINK_TYPE_SIZE           = 0xFFFFFFFF  //!< Max of IO Link types
} MXSMI_IO_LINK_TYPE;

struct MXSMI_linkInfo {
    uint32_t src_node;
    uint32_t dst_node;
    uint64_t hops;
    MXSMI_IO_LINK_TYPE type;
    uint64_t weight;
    uint64_t min_bandwidth;
    uint64_t max_bandwidth;
};
typedef struct MXSMI_linkInfo MXSMI_linkInfo;

int MXSMI_init (void);
int MXSMI_get_num_devices (uint32_t *num_devices);
int MXSMI_dev_pci_id_get(uint32_t dv_ind, uint64_t *bdfid);
int MXSMI_topo_get_link_info(uint32_t dv_ind_src, uint32_t dv_ind_dst,
                             MXSMI_linkInfo *info);

#endif
