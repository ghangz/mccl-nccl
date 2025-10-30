/*************************************************************************
 * Copyright (c) 2019-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2022 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef XML_H_
#define XML_H_

#include "mccl.h"
#include "debug.h"
#include "checks.h"
#include <stdlib.h>
#include "archinfo.h"

// A few constraints to make the implementation easy
#define MAX_STR_LEN 255
#define MAX_ATTR_COUNT 16
#define MAX_SUBS 32
#define MAX_NODES 1024

#define NODE_TYPE_NONE 0
#define NODE_TYPE_OPEN 1
#define NODE_TYPE_CLOSE 2
#define NODE_TYPE_SINGLE 3

struct mcclXmlNode {
  char name[MAX_STR_LEN+1];
  struct {
    char key[MAX_STR_LEN+1];
    char value[MAX_STR_LEN+1];
  } attrs[MAX_ATTR_COUNT+1]; // Need an extra one to consume extra params
  int nAttrs;
  int type;
  struct mcclXmlNode* parent;
  struct mcclXmlNode* subs[MAX_SUBS];
  int nSubs;
};

struct mcclXml {
  struct mcclXmlNode nodes[MAX_NODES];
  int maxIndex;
};

/* File functions */
#define NCCL_TOPO_XML_VERSION 2
mcclResult_t mcclTopoGetXmlFromFile(const char* xmlTopoFile, struct mcclXml* xml, int warn);
mcclResult_t mcclTopoDumpXmlToFile(const char* xmlTopoFile, struct mcclXml* xml);
#define NCCL_GRAPH_XML_VERSION 1
mcclResult_t mcclTopoGetXmlGraphFromFile(const char* xmlGraphFile, struct mcclXml* xml);

/* Auto-detect functions */
#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
mcclResult_t mcclTopoFillRemoteGpu(struct mcclXml* xml, const char* busId, struct mcclXmlNode** gpuNode);
#endif
mcclResult_t mcclTopoFillGpu(struct mcclXml* xml, const char* busId, struct mcclXmlNode** gpuNode);
mcclResult_t mcclTopoFillNet(struct mcclXml* xml, const char* pciPath, const char* netName, struct mcclXmlNode** netNode);

/* Remove unneeded parts */
mcclResult_t mcclTopoTrimXml(struct mcclXml* xml);

mcclResult_t mcclTopoGetStrFromSys(const char* path, const char* fileName, char* strValue);

/**************/
/* XML Struct */
/* Functions  */
/**************/

static mcclResult_t xmlGetAttrIndex(struct mcclXmlNode* node, const char* attrName, int* index) {
  *index = -1;
  const int nAttrs = node->nAttrs;
  for (int a=0; a<nAttrs; a++) {
    if (strncmp(node->attrs[a].key, attrName, MAX_STR_LEN) == 0) {
      *index = a;
      return mcclSuccess;
    }
  }
  return mcclSuccess;
}

static mcclResult_t xmlGetAttr(struct mcclXmlNode* node, const char* attrName, const char** value) {
  int index;
  NCCLCHECK(xmlGetAttrIndex(node, attrName, &index));
  *value = index == -1 ? NULL : node->attrs[index].value;
  return mcclSuccess;
}

static mcclResult_t xmlGetAttrStr(struct mcclXmlNode* node, const char* attrName, const char** value) {
  NCCLCHECK(xmlGetAttr(node, attrName, value));
  if (*value == NULL) {
    WARN("Attribute %s of node %s not found", attrName, node->name);
    return mcclInternalError;
  }
  return mcclSuccess;
}
static mcclResult_t xmlGetAttrInt(struct mcclXmlNode* node, const char* attrName, int* value) {
  const char* str;
  NCCLCHECK(xmlGetAttrStr(node, attrName, &str));
  *value = strtol(str, NULL, 0);
  return mcclSuccess;
}

static mcclResult_t xmlGetAttrIntDefault(struct mcclXmlNode* node, const char* attrName, int* value, int defaultValue) {
  const char* str;
  NCCLCHECK(xmlGetAttr(node, attrName, &str));
  *value = str ? strtol(str, NULL, 0) : defaultValue;
  return mcclSuccess;
}


static mcclResult_t xmlGetAttrFloat(struct mcclXmlNode* node, const char* attrName, float* value) {
  const char* str;
  NCCLCHECK(xmlGetAttrStr(node, attrName, &str));
  *value = strtof(str, NULL);
  return mcclSuccess;
}

static mcclResult_t xmlFindTag(struct mcclXml* xml, const char* tagName, struct mcclXmlNode** node) {
  *node = NULL;
  for (int i=0; i<xml->maxIndex; i++) {
    struct mcclXmlNode* n = xml->nodes+i;
    if (strcmp(n->name, tagName) == 0) {
      *node = n;
      return mcclSuccess;
    }
  }
  return mcclSuccess;
}

static mcclResult_t xmlFindTagKv(struct mcclXml* xml, const char* tagName, struct mcclXmlNode** node, const char* attrName, const char* attrValue) {
  *node = NULL;
  for (int i=0; i<xml->maxIndex; i++) {
    struct mcclXmlNode* n = xml->nodes+i;
    if (strcmp(n->name, tagName) == 0) {
      const char* value;
      NCCLCHECK(xmlGetAttr(n, attrName, &value));
      if (value && strcmp(value, attrValue) == 0) {
        *node = n;
        return mcclSuccess;
      }
    }
  }
  return mcclSuccess;
}

static mcclResult_t xmlSetAttr(struct mcclXmlNode* node, const char* attrName, const char* value) {
  int index;
  NCCLCHECK(xmlGetAttrIndex(node, attrName, &index));
  if (index == -1) {
    index = node->nAttrs++;
    strncpy(node->attrs[index].key, attrName, MAX_STR_LEN);
    node->attrs[index].key[MAX_STR_LEN] = '\0';
  }
  strncpy(node->attrs[index].value, value, MAX_STR_LEN);
  node->attrs[index].value[MAX_STR_LEN] = '\0';
  return mcclSuccess;
}

static mcclResult_t xmlSetAttrIfUnset(struct mcclXmlNode* node, const char* attrName, const char* value) {
  int index;
  NCCLCHECK(xmlGetAttrIndex(node, attrName, &index));
  if (index != -1) return mcclSuccess;
  index = node->nAttrs++;
  strncpy(node->attrs[index].key, attrName, MAX_STR_LEN);
  node->attrs[index].key[MAX_STR_LEN] = '\0';
  strncpy(node->attrs[index].value, value, MAX_STR_LEN);
  node->attrs[index].value[MAX_STR_LEN] = '\0';
  return mcclSuccess;
}

static mcclResult_t xmlSetAttrInt(struct mcclXmlNode* node, const char* attrName, const int value) {
  int index;
  NCCLCHECK(xmlGetAttrIndex(node, attrName, &index));
  if (index == -1) {
    index = node->nAttrs++;
    strncpy(node->attrs[index].key, attrName, MAX_STR_LEN);
    node->attrs[index].key[MAX_STR_LEN] = '\0';
  }
  snprintf(node->attrs[index].value, MAX_STR_LEN, "%d", value);
  node->attrs[index].value[MAX_STR_LEN] = '\0';
  return mcclSuccess;
}

static mcclResult_t xmlSetAttrFloat(struct mcclXmlNode* node, const char* attrName, const float value) {
  int index;
  NCCLCHECK(xmlGetAttrIndex(node, attrName, &index));
  if (index == -1) {
    index = node->nAttrs++;
    strncpy(node->attrs[index].key, attrName, MAX_STR_LEN);
    node->attrs[index].key[MAX_STR_LEN] = '\0';
  }
  snprintf(node->attrs[index].value, MAX_STR_LEN, "%g", value);
  node->attrs[index].value[MAX_STR_LEN] = '\0';
  return mcclSuccess;
}

static mcclResult_t xmlUnsetAttr(struct mcclXmlNode* node, const char* attrName) {
  int index;
  NCCLCHECK(xmlGetAttrIndex(node, attrName, &index));
  if (index == -1) return mcclSuccess;
  for (int i=index+1; i<node->nAttrs; i++) {
    strcpy(node->attrs[i-1].key, node->attrs[i].key);
    strcpy(node->attrs[i-1].value, node->attrs[i].value);
  }
  node->nAttrs--;
  return mcclSuccess;
}

static mcclResult_t xmlGetSub(struct mcclXmlNode* node, const char* subName, struct mcclXmlNode** sub) {
  *sub = NULL;
  for (int s=0; s<node->nSubs; s++) {
    if (strcmp(node->subs[s]->name, subName) == 0) {
      *sub = node->subs[s];
      return mcclSuccess;
    }
  }
  return mcclSuccess;
}

static mcclResult_t xmlGetSubKv(struct mcclXmlNode* node, const char* subName, struct mcclXmlNode** sub, const char* attrName, const char* attrValue) {
  *sub = NULL;
  for (int s=0; s<node->nSubs; s++) {
    struct mcclXmlNode* subNode = node->subs[s];
    if (strcmp(subNode->name, subName) == 0) {
      const char* value;
      NCCLCHECK(xmlGetAttr(subNode, attrName, &value));
      if (value && strcmp(value, attrValue) == 0) {
        *sub = node->subs[s];
        return mcclSuccess;
      }
    }
  }
  return mcclSuccess;
}
static mcclResult_t xmlGetSubKvInt(struct mcclXmlNode* node, const char* subName, struct mcclXmlNode** sub, const char* attrName, const int attrValue) {
  char strValue[10];
  snprintf(strValue, 10, "%d", attrValue);
  NCCLCHECK(xmlGetSubKv(node, subName, sub, attrName, strValue));
  return mcclSuccess;
}

static mcclResult_t xmlAddNode(struct mcclXml* xml, struct mcclXmlNode* parent, const char* subName, struct mcclXmlNode** sub) {
  if (xml->maxIndex == MAX_NODES) {
    WARN("Error : too many XML nodes (max %d)", MAX_NODES);
    return mcclInternalError;
  }
  struct mcclXmlNode* s = xml->nodes+xml->maxIndex++;
  s->nSubs = 0;
  s->nAttrs = 0;
  *sub = s;
  s->parent = parent;
  if (parent) parent->subs[parent->nSubs++] = s;
  strncpy(s->name, subName, MAX_STR_LEN);
  s->name[MAX_STR_LEN] = '\0';
  return mcclSuccess;
}

static mcclResult_t xmlRemoveNode(struct mcclXmlNode* node) {
  node->type = NODE_TYPE_NONE;
  struct mcclXmlNode* parent = node->parent;
  if (parent == NULL) return mcclSuccess;
  int shift = 0;
  for (int s=0; s<parent->nSubs; s++) {
    if (parent->subs[s] == node) shift = 1;
    else if (shift) parent->subs[s-1] = parent->subs[s];
  }
  parent->nSubs--;
  return mcclSuccess;
}

// Dictionary for STR -> INT conversions. No dictionary size information,
// there needs to be a last element with str == NULL.
struct kvDict {
  const char* str;
  int value;
};

static mcclResult_t kvConvertToInt(const char* str, int* value, struct kvDict* dict) {
  struct kvDict* d = dict;
  while (d->str) {
    if (strncmp(str, d->str, strlen(d->str)) == 0) {
      *value = d->value;
      return mcclSuccess;
    }
    d++;
  }
  INFO(NCCL_GRAPH, "KV Convert to int : could not find value of '%s' in dictionary, falling back to %d", str, d->value);
  *value = d->value;
  return mcclSuccess;
}
static mcclResult_t kvConvertToStr(int value, const char** str, struct kvDict* dict) {
  struct kvDict* d = dict;
  while (d->str) {
    if (value == d->value) {
      *str = d->str;
      return mcclSuccess;
    }
    d++;
  }
  WARN("KV Convert to str : could not find value %d in dictionary", value);
  return mcclInternalError;
}

typedef union {
  mcDeviceArch_t arch;
  int value;
  static_assert(sizeof(mcDeviceArch_t) == sizeof(int),
      "value must be the same size of mcDeviceArch_t.");
} mcclMcDeviceArch_t;
#endif
