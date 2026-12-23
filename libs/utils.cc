#include "includes/utils.h"
#include "includes/memrefLayout.h"

#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/MemoryBuffer.h"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <set>

using namespace mlir;

void attachDLTISpec(ModuleOp module, const SystemTopology &topology) {
  OpBuilder builder(module.getContext());

  SmallVector<Attribute> deviceAttrs;

  for (const std::string &nodeID : topology.cluster.node_ids) {
    const NodeInfo &node = topology.nodes.at(nodeID);

    auto typeEntry = DataLayoutEntryAttr::get(builder.getStringAttr("type"),
                                              builder.getStringAttr("node"));
    auto archEntry = DataLayoutEntryAttr::get(
        builder.getStringAttr("arch"), builder.getStringAttr(node.cpu_arch));
    auto costEntry = DataLayoutEntryAttr::get(
        builder.getStringAttr("cost"), builder.getF32FloatAttr(node.cost));
    auto nodeIDEntry = DataLayoutEntryAttr::get(
        builder.getStringAttr("node_id"), builder.getStringAttr(nodeID));
    auto gpuCountEntry =
        DataLayoutEntryAttr::get(builder.getStringAttr("gpu_count"),
                                 builder.getI32IntegerAttr(node.gpus.size()));

    SmallVector<Attribute> gpuArchs;
    SmallVector<Attribute> gpuIDs;
    for (const GPUInfo &gpu : node.gpus) {
      gpuArchs.push_back(builder.getStringAttr(gpu.arch));
      gpuIDs.push_back(builder.getI32IntegerAttr(gpu.id));
    }

    auto gpuArch = DataLayoutEntryAttr::get(builder.getStringAttr("gpu_arch"),
                                            builder.getArrayAttr(gpuArchs));
    // "gpu_id" records the config's GPU ids for reference: no pass or
    // runtime library reads it.
    auto gpuId = DataLayoutEntryAttr::get(builder.getStringAttr("gpu_id"),
                                          builder.getArrayAttr(gpuIDs));

    deviceAttrs.push_back(TargetDeviceSpecAttr::get(
        module.getContext(), {typeEntry, archEntry, costEntry, nodeIDEntry,
                              gpuCountEntry, gpuArch, gpuId}));
  }

  module->setAttr(kTargetDevicesAttrName, builder.getArrayAttr(deviceAttrs));
}

LogicalResult
verifyTargetDevices(Attribute attr,
                    function_ref<InFlightDiagnostic()> emitError) {
  auto devices = dyn_cast<ArrayAttr>(attr);
  if (!devices || devices.empty())
    return emitError() << "'" << kTargetDevicesAttrName
                       << "' must be a non-empty array of "
                          "#dlti.target_device_spec";

  llvm::StringSet<> nodeIds;
  for (auto [index, device] : llvm::enumerate(devices)) {
    auto entryError = [&, index = index]() {
      return emitError() << "'" << kTargetDevicesAttrName << "' entry " << index
                         << " ";
    };
    auto spec = dyn_cast<TargetDeviceSpecAttr>(device);
    if (!spec)
      return entryError() << "is not a #dlti.target_device_spec";

    auto nodeId =
        dyn_cast_or_null<StringAttr>(getDeviceAttribute(spec, "node_id"));
    if (!nodeId || nodeId.empty())
      return entryError() << "needs a non-empty string \"node_id\"";
    if (!nodeIds.insert(nodeId.getValue()).second)
      return entryError() << "repeats \"node_id\" \"" << nodeId.getValue()
                          << "\"";
    if (!isa_and_nonnull<StringAttr>(getDeviceAttribute(spec, "arch")))
      return entryError() << "needs a string \"arch\"";
    auto cost = dyn_cast_or_null<FloatAttr>(getDeviceAttribute(spec, "cost"));
    if (!cost || !std::isfinite(cost.getValueAsDouble()) ||
        !(cost.getValueAsDouble() > 0))
      return entryError() << "needs a positive, finite float \"cost\"";
    // The runtime's node table holds it in an i32.
    std::optional<int64_t> gpuCount =
        getSignlessIntValue(getDeviceAttribute(spec, "gpu_count"));
    if (!gpuCount || *gpuCount < 0 ||
        *gpuCount > std::numeric_limits<int32_t>::max())
      return entryError() << "needs a non-negative integer \"gpu_count\" "
                             "(signless or index, at most 2^31 - 1)";

    // Per-GPU arrays, if given, have one entry per GPU.
    auto checkGpuArray = [&](StringRef key, auto isElement) -> LogicalResult {
      Attribute value = getDeviceAttribute(spec, key);
      if (!value)
        return success();
      auto array = dyn_cast<ArrayAttr>(value);
      if (array && static_cast<int64_t>(array.size()) == *gpuCount &&
          llvm::all_of(array, isElement))
        return success();
      return entryError() << "has a \"" << key << "\" that is not an array of "
                          << *gpuCount << " (\"gpu_count\") "
                          << (key == "gpu_arch" ? "strings" : "integers");
    };
    if (failed(checkGpuArray("gpu_arch", llvm::IsaPred<StringAttr>)) ||
        failed(checkGpuArray("gpu_id", llvm::IsaPred<IntegerAttr>)))
      return failure();
  }
  return success();
}

FailureOr<SmallVector<TargetDeviceSpecAttr>>
getTargetDevices(Operation *anchor) {
  ModuleOp module = dyn_cast<ModuleOp>(anchor);
  if (!module)
    module = anchor->getParentOfType<ModuleOp>();
  if (!module)
    return emitError(anchor->getLoc(), "cannot find an enclosing module to "
                                       "read the cluster's devices from");

  // DhirDialect::verifyOperationAttribute has checked the entries.
  auto devices = module->getAttrOfType<ArrayAttr>(kTargetDevicesAttrName);
  if (!devices)
    return emitError(module.getLoc())
           << "the module has no cluster devices in '" << kTargetDevicesAttrName
           << "' (run dhir-attach-topology first)";
  return llvm::map_to_vector(
      devices, [](Attribute a) { return cast<TargetDeviceSpecAttr>(a); });
}

Attribute getDeviceAttribute(TargetDeviceSpecAttr deviceSpec, StringRef key) {
  for (auto entry : deviceSpec.getEntries()) {
    auto dle = dyn_cast<DataLayoutEntryAttr>(entry);
    if (!dle)
      continue;
    auto attrKey = dyn_cast<StringAttr>(dle.getKey());
    if (!attrKey)
      continue;
    if (attrKey.getValue() == key)
      return dle.getValue();
  }
  return nullptr;
}

std::optional<int64_t> getSignlessIntValue(Attribute attr) {
  auto value = dyn_cast_or_null<IntegerAttr>(attr);
  if (!value)
    return std::nullopt;
  // getInt asserts on a value that does not fit an int64_t; a type of at
  // most 64 bits rules that out without looking at the value.
  Type type = value.getType();
  if (!type.isIndex() &&
      !(type.isSignlessInteger() && type.getIntOrFloatBitWidth() > 1 &&
        type.getIntOrFloatBitWidth() <= 64))
    return std::nullopt;
  return value.getInt();
}

bool deviceHasGpus(TargetDeviceSpecAttr deviceSpec) {
  std::optional<int64_t> gpuCount =
      getSignlessIntValue(getDeviceAttribute(deviceSpec, "gpu_count"));
  return gpuCount && *gpuCount > 0;
}

//===----------------------------------------------------------------------===//
// System config
//===----------------------------------------------------------------------===//

namespace {
using json = nlohmann::json;

/// Validates the JSON as json::parse does, keeping the message of the first
/// error, which json::parse only reports as an exception (and exceptions are
/// off).
struct ParseErrorRecorder : nlohmann::json_sax<json> {
  std::string message;

  bool null() override { return true; }
  bool boolean(bool) override { return true; }
  bool number_integer(number_integer_t) override { return true; }
  bool number_unsigned(number_unsigned_t) override { return true; }
  bool number_float(number_float_t, const string_t &) override { return true; }
  bool string(string_t &) override { return true; }
  bool binary(binary_t &) override { return true; }
  bool start_object(std::size_t) override { return true; }
  bool key(string_t &) override { return true; }
  bool end_object() override { return true; }
  bool start_array(std::size_t) override { return true; }
  bool end_array() override { return true; }
  bool parse_error(std::size_t, const std::string &,
                   const nlohmann::detail::exception &ex) override {
    // Drop the "[json.exception.parse_error.101] " prefix.
    StringRef what = ex.what();
    message = what.substr(what.find("] ") + 2).str();
    return false;
  }
};

/// Finds the first key given twice in one object of a valid JSON text, which
/// json::parse accepts, keeping the last value. Records it as a JSON pointer
/// (RFC 6901), such as /nodes/n0.
struct DuplicateKeyFinder : nlohmann::json_sax<json> {
  struct Level {
    bool isObject;
    llvm::StringSet<> keys;
    std::string lastKey;
    size_t index = 0;
  };
  std::vector<Level> stack;
  std::optional<std::string> duplicate;

  static std::string escape(StringRef key) {
    std::string out;
    for (char c : key)
      out += c == '~' ? "~0" : c == '/' ? "~1" : std::string(1, c);
    return out;
  }
  // The pointer of the value being parsed.
  std::string pointer() const {
    std::string out;
    for (const Level &level : stack)
      out += "/" + (level.isObject ? escape(level.lastKey)
                                   : std::to_string(level.index));
    return out;
  }
  bool value() {
    if (!stack.empty() && !stack.back().isObject)
      ++stack.back().index;
    return true;
  }

  bool null() override { return value(); }
  bool boolean(bool) override { return value(); }
  bool number_integer(number_integer_t) override { return value(); }
  bool number_unsigned(number_unsigned_t) override { return value(); }
  bool number_float(number_float_t, const string_t &) override {
    return value();
  }
  bool string(string_t &) override { return value(); }
  bool binary(binary_t &) override { return value(); }
  bool start_object(std::size_t) override {
    stack.push_back({/*isObject=*/true, {}, {}});
    return true;
  }
  bool key(string_t &key) override {
    Level &level = stack.back();
    level.lastKey = key;
    if (!level.keys.insert(key).second) {
      duplicate = pointer();
      return false;
    }
    return true;
  }
  bool end_object() override {
    stack.pop_back();
    return value();
  }
  bool start_array(std::size_t) override {
    stack.push_back({/*isObject=*/false, {}, {}});
    return true;
  }
  bool end_array() override {
    stack.pop_back();
    return value();
  }
  bool parse_error(std::size_t, const std::string &,
                   const nlohmann::detail::exception &) override {
    return false;
  }
};

/// The first key of `object` that is not in `known`.
std::optional<std::string> findUnknownKey(const json &object,
                                          ArrayRef<StringRef> known) {
  for (auto it = object.begin(); it != object.end(); ++it)
    if (!llvm::is_contained(known, StringRef(it.key())))
      return it.key();
  return std::nullopt;
}

bool isNonEmptyString(const json &value) {
  return value.is_string() && !value.get_ref<const std::string &>().empty();
}

// Each decode function fills its struct from the JSON, checking every field,
// and returns what is wrong with it, or std::nullopt.

std::optional<std::string> decodeGPU(const json &gpu, GPUInfo &out) {
  const char *shape = "each of 'gpus' needs a non-negative integer 'id', a "
                      "non-empty string 'arch' and, if given, a string 'model'";
  if (!gpu.is_object())
    return shape;
  if (std::optional<std::string> key =
          findUnknownKey(gpu, {"id", "arch", "model"}))
    return "unknown key '" + *key + "' in 'gpus'";
  auto id = gpu.find("id");
  auto arch = gpu.find("arch");
  auto model = gpu.find("model");
  // A negative int64 also catches unsigned values above INT64_MAX.
  if (id == gpu.end() || !id->is_number_integer() || id->get<int64_t>() < 0 ||
      id->get<int64_t>() > INT32_MAX)
    return shape;
  if (arch == gpu.end() || !isNonEmptyString(*arch))
    return shape;
  if (model != gpu.end() && !model->is_string())
    return shape;

  out.id = id->get<int>();
  out.arch = arch->get<std::string>();
  return std::nullopt;
}

std::optional<std::string> decodeNode(const json &node, NodeInfo &out) {
  if (!node.is_object())
    return std::string("must be an object");
  if (std::optional<std::string> key =
          findUnknownKey(node, {"cpu_arch", "gpus", "cost"}))
    return "unknown key '" + *key + "'";

  auto cpuArch = node.find("cpu_arch");
  if (cpuArch == node.end() || !isNonEmptyString(*cpuArch))
    return std::string("'cpu_arch' must be a non-empty string");
  out.cpu_arch = cpuArch->get<std::string>();

  auto gpus = node.find("gpus");
  if (gpus == node.end() || !gpus->is_array())
    return std::string("'gpus' must be an array");
  std::set<int> gpuIds;
  for (const json &gpu : *gpus) {
    GPUInfo info;
    if (std::optional<std::string> error = decodeGPU(gpu, info))
      return error;
    if (!gpuIds.insert(info.id).second)
      return "GPU id " + std::to_string(info.id) + " appears twice";
    out.gpus.push_back(std::move(info));
  }

  // The cost is stored as an f32, so it has to fit one: below FLT_MIN it
  // would lose precision or round to 0, which the device verifier rejects.
  out.cost = 1.0f;
  auto cost = node.find("cost");
  if (cost != node.end()) {
    double value = cost->is_number() ? cost->get<double>() : 0.0;
    if (!(value >= FLT_MIN) || value > FLT_MAX)
      return std::string("'cost' must be a positive number that fits a "
                         "32-bit float (from 1.17549435e-38 to "
                         "3.40282347e+38)");
    out.cost = static_cast<float>(value);
  }
  return std::nullopt;
}

std::optional<std::string> decodeConfig(const json &config,
                                        SystemTopology &out) {
  auto cluster = config.find("cluster");
  if (cluster == config.end() || !cluster->is_object())
    return std::string("'cluster' must be an object");
  auto nodes = config.find("nodes");
  if (nodes == config.end() || !nodes->is_object())
    return std::string("'nodes' must be an object");
  if (std::optional<std::string> key =
          findUnknownKey(*cluster, {"world_size", "node_ids"}))
    return "unknown key '" + *key + "' in 'cluster'";

  auto worldSize = cluster->find("world_size");
  if (worldSize == cluster->end() || !worldSize->is_number_integer())
    return std::string("'cluster.world_size' must be an integer");

  const char *badNodeIds =
      "'cluster.node_ids' must be a non-empty array of node names";
  auto nodeIds = cluster->find("node_ids");
  if (nodeIds == cluster->end() || !nodeIds->is_array() || nodeIds->empty())
    return std::string(badNodeIds);
  std::set<std::string> seen;
  for (const json &id : *nodeIds) {
    if (!isNonEmptyString(id))
      return std::string(badNodeIds);
    const std::string &name = id.get_ref<const std::string &>();
    if (!nodes->contains(name))
      return "node '" + name + "' is in 'cluster.node_ids' but not in 'nodes'";
    if (!seen.insert(name).second)
      return "node '" + name + "' is in 'cluster.node_ids' twice";
    out.cluster.node_ids.push_back(name);
  }
  // A negative int64 also catches unsigned values above INT64_MAX.
  if (worldSize->get<int64_t>() != static_cast<int64_t>(seen.size()))
    return "'cluster.world_size' must equal the number of 'cluster.node_ids' "
           "(" +
           std::to_string(seen.size()) + ")";

  for (auto node = nodes->begin(); node != nodes->end(); ++node) {
    std::string where = "node '" + node.key() + "': ";
    if (!seen.count(node.key()))
      return where + "not in 'cluster.node_ids', so it would be ignored";
    NodeInfo info;
    if (std::optional<std::string> error = decodeNode(*node, info))
      return where + *error;
    out.nodes[node.key()] = std::move(info);
  }
  return std::nullopt;
}
} // namespace

FailureOr<SystemTopology> parseSystemConfig(StringRef configFile,
                                            Location loc) {
  // Unlike std::ifstream, this also fails cleanly on a directory.
  auto file = llvm::MemoryBuffer::getFile(configFile, /*IsText=*/true);
  if (!file)
    return emitError(loc, "could not open system config '")
           << configFile << "': " << file.getError().message();

  StringRef text = (*file)->getBuffer();
  json config = json::parse(text.begin(), text.end(), /*cb=*/nullptr,
                            /*allow_exceptions=*/false);
  if (config.is_discarded()) {
    ParseErrorRecorder recorder;
    json::sax_parse(text.begin(), text.end(), &recorder);
    return emitError(loc, "system config '")
           << configFile << "' is not valid JSON: " << recorder.message;
  }
  // json::parse keeps the last of two values of one key: a node given twice
  // would silently replace the first.
  DuplicateKeyFinder duplicates;
  json::sax_parse(text.begin(), text.end(), &duplicates);
  if (duplicates.duplicate)
    return emitError(loc, "system config '")
           << configFile << "' gives the key at " << *duplicates.duplicate
           << " twice";

  SystemTopology topology;
  if (std::optional<std::string> error = decodeConfig(config, topology))
    return emitError(loc, "system config '") << configFile << "': " << *error;
  return topology;
}

FailureOr<SmallVector<DeviceChunk>>
computeCostBasedChunks(Operation *anchor,
                       ArrayRef<TargetDeviceSpecAttr> devices, int64_t lb,
                       int64_t ub, int64_t step) {
  if (devices.empty()) {
    anchor->emitError("no target devices to partition over");
    return failure();
  }
  if (step <= 0) {
    anchor->emitError("cannot partition a loop whose step is not positive");
    return failure();
  }
  if (ub <= lb) {
    anchor->emitError("cannot partition an empty iteration range");
    return failure();
  }
  int64_t total = llvm::divideCeil(ub - lb, step);

  const size_t n = devices.size();
  SmallVector<double> costs, weights;
  double weightSum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double cost = 1.0;
    if (auto costAttr =
            dyn_cast_or_null<FloatAttr>(getDeviceAttribute(devices[i], "cost")))
      cost = costAttr.getValueAsDouble();
    if (!(cost > 0.0)) {
      anchor->emitError("device cost must be > 0");
      return failure();
    }
    costs.push_back(cost);
    weights.push_back(1.0 / cost);
    weightSum += 1.0 / cost;
  }

  // Largest-remainder apportionment: each device gets the whole part of its
  // share of the iterations, and the iterations left over go one each to the
  // devices with the largest fractional parts (on a tie, the cheaper device,
  // then the earlier one). So a device never gets an iteration that a device
  // with a larger claim to it does not.
  SmallVector<int64_t> sizes;
  SmallVector<double> fractions;
  int64_t assigned = 0;
  for (size_t i = 0; i < n; ++i) {
    double share = (weights[i] / weightSum) * static_cast<double>(total);
    int64_t c = static_cast<int64_t>(share);
    sizes.push_back(c);
    fractions.push_back(share - static_cast<double>(c));
    assigned += c;
  }
  auto order = llvm::to_vector(llvm::seq<size_t>(0, n));
  llvm::stable_sort(order, [&](size_t a, size_t b) {
    if (fractions[a] != fractions[b])
      return fractions[a] > fractions[b];
    return costs[a] < costs[b];
  });
  // Each whole part is less than one iteration short of its share.
  int64_t remainder = total - assigned;
  assert(remainder >= 0 && remainder <= static_cast<int64_t>(n) &&
         "at most one iteration is left over per device");
  for (int64_t i = 0; i < remainder; ++i)
    sizes[order[i]]++;

  SmallVector<DeviceChunk> chunks;
  int64_t cur = lb;
  for (size_t i = 0; i < n; ++i) {
    if (sizes[i] <= 0)
      continue;
    int64_t next = cur + sizes[i] * step;
    chunks.push_back({cur, next, devices[i], static_cast<int>(i)});
    cur = next;
  }
  chunks.back().end = lb + (total - 1) * step + 1;
  return chunks;
}

int64_t nextRepId(Operation *root) {
  int64_t maxId = 0;
  root->walk([&](Operation *op) {
    StringRef key;
    if (isa<dhir::TaskOp>(op))
      key = "repId";
    else if (isa<dhir::ReplicateOp>(op))
      key = "replicateID";
    else
      return;
    if (std::optional<int64_t> id = getSignlessIntValue(op->getAttr(key)))
      maxId = std::max<int64_t>(maxId, *id);
  });
  return maxId + 1;
}

FailureOr<Value> makeSliceAlongDim(RewriterBase &rw, Location loc, Value v,
                                   int64_t dim, int64_t start, int64_t size) {
  auto type = dyn_cast<MemRefType>(v.getType());
  if (!type)
    return emitError(loc) << "cannot slice a value of type " << v.getType()
                          << ", which is not a memref";
  if (dim < 0 || dim >= type.getRank())
    return emitError(loc) << "cannot slice dimension " << dim << " of " << type;
  if (start < 0 || size < 0 ||
      (!type.isDynamicDim(dim) && start + size > type.getDimSize(dim)))
    return emitError(loc) << "cannot slice [" << start << ", " << start + size
                          << ") of dimension " << dim << " of " << type;

  SmallVector<OpFoldResult> offsets, sizes, strides;
  for (int64_t d = 0; d < type.getRank(); ++d) {
    strides.push_back(rw.getIndexAttr(1));
    if (d == dim) {
      offsets.push_back(rw.getIndexAttr(start));
      sizes.push_back(rw.getIndexAttr(size));
    } else {
      offsets.push_back(rw.getIndexAttr(0));
      if (type.isDynamicDim(d))
        sizes.push_back(
            OpFoldResult(rw.create<memref::DimOp>(loc, v, d).getResult()));
      else
        sizes.push_back(rw.getIndexAttr(type.getDimSize(d)));
    }
  }
  return Value(rw.create<memref::SubViewOp>(loc, v, offsets, sizes, strides));
}

dhir::TaskOp createTaskShell(RewriterBase &rw, Location loc,
                             const TaskSpec &s) {
  auto task = rw.create<dhir::TaskOp>(
      loc, dhir::TaskRefType::get(rw.getContext()), s.device,
      ValueRange(s.reads), ValueRange(s.writes),
      rw.getDenseI64ArrayAttr({s.outStart, s.outEnd}), ValueRange(s.bases));

  task->setAttr("name", rw.getStringAttr(s.name));
  task->setAttr("needBroadcast", rw.getBoolAttr(s.needBroadcast));
  task->setAttr("repId", s.repId ? s.repId : rw.getI64IntegerAttr(0));
  if (s.partitioned)
    task->setAttr("partitioned", rw.getBoolAttr(*s.partitioned));

  OpBuilder::InsertionGuard guard(rw);
  Block *blk = &task.getRegion().front();
  rw.setInsertionPointToEnd(blk);
  if (blk->empty() || !blk->back().hasTrait<OpTrait::IsTerminator>())
    rw.create<dhir::YieldOp>(rw.getUnknownLoc());
  return task;
}

static bool isContiguousRegion(ArrayRef<int64_t> offsets,
                               ArrayRef<int64_t> sizes,
                               ArrayRef<int64_t> baseShape) {
  size_t n = sizes.size();
  size_t k = 0;
  while (k < n && sizes[k] == 1)
    ++k;
  for (size_t d = k + 1; d < n; ++d) {
    if (ShapedType::isDynamic(baseShape[d]))
      continue;
    if (offsets[d] != 0 || sizes[d] != baseShape[d])
      return false;
  }
  return true;
}

static bool getStaticSubview(Value v, Value &base,
                             SmallVectorImpl<int64_t> &offsets,
                             SmallVectorImpl<int64_t> &sizes,
                             SmallVectorImpl<int64_t> &baseShape,
                             bool &unitStrides) {
  auto sv = v.getDefiningOp<memref::SubViewOp>();
  if (!sv)
    return false;
  auto srcType = dyn_cast<MemRefType>(sv.getSource().getType());
  if (!srcType)
    return false;
  auto isDyn = [](int64_t x) { return ShapedType::isDynamic(x); };
  if (llvm::any_of(sv.getStaticOffsets(), isDyn) ||
      llvm::any_of(sv.getStaticSizes(), isDyn) ||
      llvm::any_of(sv.getStaticStrides(), isDyn))
    return false;
  base = sv.getSource();
  offsets.assign(sv.getStaticOffsets().begin(), sv.getStaticOffsets().end());
  sizes.assign(sv.getStaticSizes().begin(), sv.getStaticSizes().end());
  baseShape.assign(srcType.getShape().begin(), srcType.getShape().end());
  unitStrides =
      llvm::all_of(sv.getStaticStrides(), [](int64_t s) { return s == 1; });
  return true;
}

LogicalResult checkContiguousForMPI(OpBuilder &b, Location loc, Value buf) {
  Value base;
  SmallVector<int64_t> offs, sizes, shape;
  bool unit = true;
  if (getStaticSubview(buf, base, offs, sizes, shape, unit) &&
      (!unit || !isContiguousRegion(offs, sizes, shape)))
    return emitError(loc)
           << "MPI transfer of a non-contiguous memref region is not supported "
              "(partition dimension must be the outermost dimension of the "
              "output)";

  auto type = cast<MemRefType>(buf.getType());
  if (getContiguity(type) == Contiguity::NonContiguous)
    return emitError(loc) << "MPI transfer of a non-contiguous memref is not "
                             "supported: "
                          << type;
  if (type.hasStaticShape() &&
      type.getNumElements() > std::numeric_limits<int32_t>::max())
    return emitError(loc) << "MPI transfer of " << type
                          << ", which has more elements than an MPI count "
                             "(int32) can hold";
  return success();
}

FailureOr<Value> getTaskOutputRegion(OpBuilder &b, Location loc, Value written,
                                     ArrayRef<int64_t> outRanges) {
  // A subview is the region the task wrote: linalg-to-dhir and
  // dhir-lower-replicate make one per task, along the partitioned dimension,
  // which is not always dimension 0, so outRanges cannot be checked against
  // it.
  if (written.getDefiningOp<memref::SubViewOp>())
    return written;

  auto type = dyn_cast<MemRefType>(written.getType());
  if (!type)
    return emitError(loc) << "task output is not a memref";
  if (type.getRank() == 0)
    return written;
  // TaskOp's verifier checks the shape of outRanges; these checks only guard
  // the subview below.
  if (outRanges.size() != 2 || outRanges[0] < 0 || outRanges[0] > outRanges[1])
    return emitError(loc) << "task has malformed outRanges";
  if (!type.isDynamicDim(0) && outRanges[1] > type.getDimSize(0))
    return emitError(loc) << "task's outRanges [" << outRanges[0] << ", "
                          << outRanges[1] << ") exceed dimension 0 of its "
                          << "output " << type;

  SmallVector<OpFoldResult> offsets, sizes, strides;
  for (int64_t d = 0; d < type.getRank(); ++d) {
    strides.push_back(b.getIndexAttr(1));
    if (d == 0) {
      offsets.push_back(b.getIndexAttr(outRanges[0]));
      sizes.push_back(b.getIndexAttr(outRanges[1] - outRanges[0]));
    } else {
      offsets.push_back(b.getIndexAttr(0));
      if (type.isDynamicDim(d))
        sizes.push_back(
            OpFoldResult(b.create<memref::DimOp>(loc, written, d).getResult()));
      else
        sizes.push_back(b.getIndexAttr(type.getDimSize(d)));
    }
  }
  return Value(
      b.create<memref::SubViewOp>(loc, written, offsets, sizes, strides));
}

FailureOr<func::FuncOp> getOrDeclareRuntimeFunction(ModuleOp module,
                                                    OpBuilder &b, Location loc,
                                                    StringRef name,
                                                    FunctionType type) {
  Operation *existing = SymbolTable::lookupSymbolIn(module, name);
  if (!existing) {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(module.getBody());
    auto decl = b.create<func::FuncOp>(loc, name, type);
    decl.setPrivate();
    return decl;
  }
  auto decl = dyn_cast<func::FuncOp>(existing);
  if (decl && decl.isDeclaration() && decl.getFunctionType() == type)
    return decl;
  InFlightDiagnostic diag =
      emitError(loc) << "the module already has a symbol '" << name
                     << "' that is not a func.func declaration of type " << type
                     << ", the DHIR runtime function the lowered "
                     << "schedule calls";
  diag.attachNote(existing->getLoc()) << "the existing symbol";
  return diag;
}

FailureOr<LLVM::GlobalOp> getOrCreateConstantGlobal(ModuleOp module,
                                                    OpBuilder &b, Location loc,
                                                    StringRef name, Type type,
                                                    Attribute value,
                                                    StringRef what) {
  Operation *existing = SymbolTable::lookupSymbolIn(module, name);
  if (!existing) {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(module.getBody());
    return b.create<LLVM::GlobalOp>(loc, type, /*isConstant=*/true,
                                    LLVM::Linkage::Internal, name, value);
  }
  auto global = dyn_cast<LLVM::GlobalOp>(existing);
  if (global && global.getConstant() && global.getGlobalType() == type &&
      global.getValueAttr() == value)
    return global;
  InFlightDiagnostic diag = emitError(loc)
                            << "the module already has a symbol '" << name
                            << "', which dhir-to-mpi needs for " << what;
  diag.attachNote(existing->getLoc()) << "the existing symbol";
  return diag;
}

FailureOr<int64_t> getElementBytes(Operation *anchor, Location loc,
                                   Type elementType) {
  if (!elementType.isIntOrIndexOrFloat() && !isa<ComplexType>(elementType))
    return emitError(loc) << "a buffer of element type " << elementType
                          << " cannot be sent to other nodes";
  DataLayout layout = DataLayout::closest(anchor);
  return static_cast<int64_t>(
      llvm::alignTo(layout.getTypeSize(elementType).getFixedValue(),
                    layout.getTypeABIAlignment(elementType)));
}

Value getFirstElementPtr(OpBuilder &b, Location loc, Value buffer,
                         int64_t elementBytes) {
  auto type = cast<MemRefType>(buffer.getType());
  Value address = b.create<memref::ExtractAlignedPointerAsIndexOp>(loc, buffer);
  SmallVector<int64_t> strides;
  int64_t staticOffset = ShapedType::kDynamic;
  if (failed(type.getStridesAndOffset(strides, staticOffset)))
    staticOffset = ShapedType::kDynamic;
  if (staticOffset != 0) {
    Value bytes;
    if (ShapedType::isDynamic(staticOffset)) {
      Value offset =
          b.create<memref::ExtractStridedMetadataOp>(loc, buffer).getOffset();
      bytes = b.create<arith::MulIOp>(
          loc, offset, b.create<arith::ConstantIndexOp>(loc, elementBytes));
    } else {
      bytes =
          b.create<arith::ConstantIndexOp>(loc, staticOffset * elementBytes);
    }
    address = b.create<arith::AddIOp>(loc, address, bytes);
  }
  Value integer = b.create<arith::IndexCastOp>(loc, b.getI64Type(), address);
  return b.create<LLVM::IntToPtrOp>(
      loc, LLVM::LLVMPointerType::get(b.getContext()), integer);
}

namespace {

// One transfer of a level: the region of one task, or the adjacent regions of
// one buffer that tasks of ascending nodes wrote, merged into one.
struct RegionTransfer {
  // The region of the first task.
  Value buffer;
  // If `isStaticView`, the region is [offsets, offsets + sizes) of `base`.
  bool isStaticView = false;
  Value base;
  SmallVector<int64_t> offsets, sizes, baseShape;
  // The nodes that wrote a part of it, ascending, and how many elements; their
  // parts lie one after another. A region that is not a static view has one
  // node and no count.
  SmallVector<std::pair<int, int64_t>> parts;
  bool toAllNodes = false;
  bool merged = false;

  explicit RegionTransfer(const TaskOutputRegion &region)
      : buffer(region.buffer), toAllNodes(region.toAllNodes) {
    bool unitStrides = true;
    isStaticView = getStaticSubview(buffer, base, offsets, sizes, baseShape,
                                    unitStrides) &&
                   unitStrides;
    int64_t elements = 0;
    if (isStaticView)
      elements = llvm::product_of(sizes);
    parts.push_back({region.node, elements});
  }

  // Whether `other` is the same region, so that the later of two tasks that
  // wrote it decides its contents.
  bool sameRegion(const RegionTransfer &other) const {
    if (buffer == other.buffer)
      return true;
    return isStaticView && other.isStaticView && base == other.base &&
           offsets == other.offsets && sizes == other.sizes;
  }

  // Whether the region [offsets, offsets + regionSizes) of `base` is
  // contiguous, by its type.
  Contiguity contiguityOf(ArrayRef<int64_t> regionSizes) const {
    SmallVector<int64_t> strides(regionSizes.size(), 1);
    return getContiguity(memref::SubViewOp::inferResultType(
        cast<MemRefType>(base.getType()), offsets, regionSizes, strides));
  }

  // Appends the region of one task, `next`, if it follows this one in memory,
  // its node does not come before the last one here, and the two together can
  // be sent as each can: they are as contiguous, and few enough elements.
  bool append(const RegionTransfer &next) {
    auto [node, elements] = next.parts.front();
    if (!isStaticView || !next.isStaticView || base != next.base ||
        toAllNodes != next.toAllNodes || node < parts.back().first)
      return false;
    std::optional<size_t> along;
    for (size_t d = 0; d < sizes.size(); ++d) {
      if (offsets[d] == next.offsets[d] && sizes[d] == next.sizes[d])
        continue;
      if (along || offsets[d] + sizes[d] != next.offsets[d])
        return false;
      along = d;
    }
    if (!along)
      return false;
    // Two half rows of adjacent rows are each contiguous, but together they
    // are not.
    SmallVector<int64_t> together = sizes;
    together[*along] += next.sizes[*along];
    if (!isContiguousRegion(offsets, together, baseShape))
      return false;
    // Nor are adjacent rows if the base is itself a view with gaps between its
    // rows, which only its layout shows.
    Contiguity merging = contiguityOf(together);
    if (merging == Contiguity::NonContiguous ||
        (merging == Contiguity::Unknown &&
         contiguityOf(sizes) == Contiguity::Contiguous &&
         next.contiguityOf(next.sizes) == Contiguity::Contiguous))
      return false;
    // Each may fit an MPI count when together they do not.
    if (llvm::product_of(together) > std::numeric_limits<int32_t>::max())
      return false;
    sizes = std::move(together);
    if (parts.back().first == node)
      parts.back().second += elements;
    else
      parts.push_back({node, elements});
    merged = true;
    return true;
  }
};

} // namespace

// The rank that runs `node`.
static Value loadRankOfNode(OpBuilder &b, Location loc,
                            const ClusterValues &cluster, int node) {
  Value index = b.create<arith::ConstantIndexOp>(loc, node);
  return b.create<memref::LoadOp>(loc, cluster.nodeToRank, ValueRange{index});
}

// Sends `buffer` from the rank of `node`, which is not node 0, to node 0's.
static void emitSendToNodeZero(OpBuilder &b, Location loc,
                               const ClusterValues &cluster, Value buffer,
                               int node) {
  auto retVal = mpi::RetvalType::get(b.getContext());
  Value tag = b.create<arith::ConstantIntOp>(loc, 0, 32);
  Value rootRank = loadRankOfNode(b, loc, cluster, 0);
  Value ownerRank = loadRankOfNode(b, loc, cluster, node);
  Value isRoot = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                         cluster.rank, rootRank);
  Value isOwner = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                          cluster.rank, ownerRank);
  b.create<scf::IfOp>(
      loc, isRoot,
      [&](OpBuilder &b, Location loc) {
        b.create<mpi::RecvOp>(loc, retVal, buffer, tag, ownerRank,
                              cluster.comm);
        b.create<scf::YieldOp>(loc);
      },
      [&](OpBuilder &b, Location loc) {
        b.create<scf::IfOp>(loc, isOwner, [&](OpBuilder &b, Location loc) {
          b.create<mpi::SendOp>(loc, retVal, buffer, tag, rootRank,
                                cluster.comm);
          b.create<scf::YieldOp>(loc);
        });
        b.create<scf::YieldOp>(loc);
      });
}

// Calls the runtime library's `name` (libs/regionExchange.cc).
static LogicalResult callRuntime(OpBuilder &b, Location loc,
                                 const ClusterValues &cluster, StringRef name,
                                 ValueRange args) {
  FailureOr<func::FuncOp> callee = getOrDeclareRuntimeFunction(
      cluster.module, b, loc, name,
      b.getFunctionType(args.getTypes(), TypeRange{}));
  if (failed(callee))
    return failure();
  b.create<func::CallOp>(loc, *callee, args);
  return success();
}

// Calls dhir_comm_allgather or dhir_comm_gather for a region several nodes
// wrote a part of.
static LogicalResult emitGatherOfParts(OpBuilder &b, Location loc,
                                       const ClusterValues &cluster,
                                       const RegionTransfer &transfer,
                                       Value data, Value elementBytes) {
  SmallVector<int64_t> counts(cluster.numNodes, 0);
  for (auto [node, elements] : transfer.parts)
    counts[node] = elements;
  std::string name = "__dhir_node_counts";
  for (int64_t count : counts)
    name += "_" + std::to_string(count);
  FailureOr<LLVM::GlobalOp> global = getOrCreateConstantGlobal(
      cluster.module, b, loc, name,
      LLVM::LLVMArrayType::get(b.getI64Type(), counts.size()),
      b.getI64TensorAttr(counts), "the sizes of the nodes' parts of a buffer");
  if (failed(global))
    return failure();
  Value countsPtr = b.create<LLVM::AddressOfOp>(loc, *global);
  Value numNodes = b.create<arith::ConstantIntOp>(loc, cluster.numNodes, 32);
  return callRuntime(
      b, loc, cluster,
      transfer.toAllNodes ? "dhir_comm_allgather" : "dhir_comm_gather",
      {data, elementBytes, countsPtr, cluster.nodeToRankPtr, numNodes});
}

// Checks, when the program runs, that `buffer` is contiguous, if its type
// leaves that open.
static LogicalResult emitContiguityCheck(OpBuilder &b, Location loc,
                                         const ClusterValues &cluster,
                                         Value buffer) {
  auto type = cast<MemRefType>(buffer.getType());
  if (getContiguity(type) != Contiguity::Unknown)
    return success();
  auto metadata = b.create<memref::ExtractStridedMetadataOp>(loc, buffer);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  auto equal = [&](Value lhs, Value rhs) -> Value {
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, lhs, rhs);
  };
  // Each dimension of size other than 1 has the stride of the elements after
  // it, or there are no elements.
  Value elements = one;
  Value contiguous = b.create<arith::ConstantIntOp>(loc, 1, 1);
  for (int64_t d = type.getRank() - 1; d >= 0; --d) {
    Value size = metadata.getSizes()[d];
    Value fits = b.create<arith::OrIOp>(
        loc, equal(size, one), equal(metadata.getStrides()[d], elements));
    contiguous = b.create<arith::AndIOp>(loc, contiguous, fits);
    elements = b.create<arith::MulIOp>(loc, elements, size);
  }
  contiguous = b.create<arith::OrIOp>(loc, contiguous, equal(elements, zero));
  Value flag = b.create<arith::ExtUIOp>(loc, b.getI32Type(), contiguous);
  return callRuntime(b, loc, cluster, "dhir_comm_check_contiguous", flag);
}

// Calls dhir_comm_bcast for a region one node wrote.
static LogicalResult emitBroadcast(OpBuilder &b, Location loc,
                                   const ClusterValues &cluster, Value buffer,
                                   int node, Value data, Value elementBytes) {
  auto type = cast<MemRefType>(buffer.getType());
  Value count;
  if (type.hasStaticShape()) {
    count = b.create<arith::ConstantIntOp>(loc, type.getNumElements(), 64);
  } else {
    Value elements = b.create<arith::ConstantIndexOp>(loc, 1);
    for (int64_t d = 0; d < type.getRank(); ++d)
      elements = b.create<arith::MulIOp>(
          loc, elements, b.create<memref::DimOp>(loc, buffer, d));
    count = b.create<arith::IndexCastOp>(loc, b.getI64Type(), elements);
  }
  Value root = loadRankOfNode(b, loc, cluster, node);
  return callRuntime(b, loc, cluster, "dhir_comm_bcast",
                     {data, elementBytes, count, root});
}

LogicalResult emitRegionExchange(OpBuilder &b, Location loc,
                                 const ClusterValues &cluster,
                                 ArrayRef<TaskOutputRegion> regions) {
  if (cluster.numNodes == 1)
    return success();

  std::vector<RegionTransfer> single;
  for (const TaskOutputRegion &region : regions) {
    RegionTransfer transfer(region);
    // Where several tasks wrote the same region, the last one's contents count.
    llvm::erase_if(single, [&](const RegionTransfer &earlier) {
      if (!earlier.sameRegion(transfer))
        return false;
      transfer.toAllNodes |= earlier.toAllNodes;
      return true;
    });
    single.push_back(std::move(transfer));
  }

  std::vector<RegionTransfer> transfers;
  for (RegionTransfer &next : single)
    if (llvm::none_of(transfers, [&](RegionTransfer &transfer) {
          return transfer.append(next);
        }))
      transfers.push_back(std::move(next));

  for (const RegionTransfer &transfer : transfers) {
    bool oneNode = transfer.parts.size() == 1;
    int firstNode = transfer.parts.front().first;
    // Node 0 has what it wrote.
    if (!transfer.toAllNodes && oneNode && firstNode == 0)
      continue;

    Value buffer = transfer.buffer;
    if (transfer.merged) {
      SmallVector<OpFoldResult> strides(transfer.sizes.size(),
                                        b.getIndexAttr(1));
      buffer = b.create<memref::SubViewOp>(
          loc, transfer.base,
          getAsIndexOpFoldResult(b.getContext(), transfer.offsets),
          getAsIndexOpFoldResult(b.getContext(), transfer.sizes), strides);
    }
    if (failed(checkContiguousForMPI(b, loc, buffer)))
      return failure();

    if (!transfer.toAllNodes && oneNode) {
      emitSendToNodeZero(b, loc, cluster, buffer, firstNode);
      continue;
    }

    auto type = cast<MemRefType>(buffer.getType());
    FailureOr<int64_t> bytes =
        getElementBytes(cluster.module, loc, type.getElementType());
    if (failed(bytes) || failed(emitContiguityCheck(b, loc, cluster, buffer)))
      return failure();
    Value data = getFirstElementPtr(b, loc, buffer, *bytes);
    Value elementBytes = b.create<arith::ConstantIntOp>(loc, *bytes, 64);
    if (failed(oneNode ? emitBroadcast(b, loc, cluster, buffer, firstNode, data,
                                       elementBytes)
                       : emitGatherOfParts(b, loc, cluster, transfer, data,
                                           elementBytes)))
      return failure();
  }
  return success();
}
