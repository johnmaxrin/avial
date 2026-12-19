#include "includes/utils.h"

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
                       int64_t ub) {
  if (devices.empty()) {
    anchor->emitError("no target devices to partition over");
    return failure();
  }
  int64_t total = ub - lb;
  if (total <= 0) {
    anchor->emitError("cannot partition an empty iteration range");
    return failure();
  }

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
  int64_t remainder = total - assigned;
  for (int64_t i = 0; i < remainder; ++i)
    sizes[order[i % n]]++;

  SmallVector<DeviceChunk> chunks;
  int64_t cur = lb;
  for (size_t i = 0; i < n; ++i) {
    if (sizes[i] <= 0)
      continue;
    chunks.push_back({cur, cur + sizes[i], devices[i], static_cast<int>(i)});
    cur += sizes[i];
  }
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
      ValueRange(s.reads), rw.getDenseI64ArrayAttr({0, 0}),
      ValueRange(s.writes), rw.getDenseI64ArrayAttr({s.outStart, s.outEnd}),
      ValueRange(s.bases));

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

// Assert at runtime that `buf` is row-major contiguous (unit dims and empty
// buffers may have any stride). Used when its strides are not static, so
// neither we nor MPIToLLVM can check them.
static void emitRuntimeContiguityAssert(OpBuilder &b, Location loc, Value buf,
                                        int64_t rank) {
  auto md = b.create<memref::ExtractStridedMetadataOp>(loc, buf);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value ok = b.create<arith::ConstantIntOp>(loc, 1, 1);
  Value empty = b.create<arith::ConstantIntOp>(loc, 0, 1);
  Value expected = one;
  for (int64_t d = rank - 1; d >= 0; --d) {
    Value size = md.getSizes()[d];
    Value stride = md.getStrides()[d];
    Value unitDim =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, size, one);
    Value match = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, stride,
                                          expected);
    ok = b.create<arith::AndIOp>(loc, ok,
                                 b.create<arith::OrIOp>(loc, unitDim, match));
    empty = b.create<arith::OrIOp>(
        loc, empty,
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, size, zero));
    expected = b.create<arith::MulIOp>(loc, expected, size);
  }
  ok = b.create<arith::OrIOp>(loc, ok, empty);
  b.create<cf::AssertOp>(
      loc, ok, "dhir: non-contiguous memref passed to an MPI transfer");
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

  // Static strides are checked when lowering MPI ops to LLVM; dynamic ones only
  // at runtime.
  auto type = cast<MemRefType>(buf.getType());
  SmallVector<int64_t> strides;
  int64_t offset;
  if (type.getRank() > 0 &&
      succeeded(type.getStridesAndOffset(strides, offset)) &&
      llvm::any_of(strides, ShapedType::isDynamic))
    emitRuntimeContiguityAssert(b, loc, buf, type.getRank());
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

static void emitBroadcastOfRegion(OpBuilder &b, Location loc, Value buf,
                                  Value rank, Value rootRank, Value comm,
                                  Type retVal, Value tag, Value numRanks) {
  auto cond = b.create<arith::CmpIOp>(loc, b.getI1Type(),
                                      arith::CmpIPredicate::eq, rank, rootRank);
  auto ifOp = b.create<scf::IfOp>(loc, TypeRange{}, cond, true);

  OpBuilder thenBuilder = ifOp.getThenBodyBuilder(b.getListener());
  auto zeroIndex = thenBuilder.create<arith::ConstantIndexOp>(loc, 0);
  auto step = thenBuilder.create<arith::ConstantIndexOp>(loc, 1);

  Value numRanksIndex = numRanks;
  if (isa<IntegerType>(numRanks.getType()))
    numRanksIndex =
        thenBuilder.create<arith::IndexCastOp>(loc, b.getIndexType(), numRanks);

  auto forOp =
      thenBuilder.create<scf::ForOp>(loc, zeroIndex, numRanksIndex, step);
  OpBuilder forBuilder(forOp.getBody(), forOp.getBody()->begin());
  auto targetRankI32 = forBuilder.create<arith::IndexCastOp>(
      loc, b.getI32Type(), forOp.getInductionVar());
  auto sendCond = forBuilder.create<arith::CmpIOp>(
      loc, b.getI1Type(), arith::CmpIPredicate::ne, targetRankI32, rootRank);
  auto sendIf = forBuilder.create<scf::IfOp>(loc, TypeRange{}, sendCond, false);
  OpBuilder sendBuilder = sendIf.getThenBodyBuilder(forBuilder.getListener());
  sendBuilder.create<mpi::SendOp>(loc, retVal, buf, tag, targetRankI32, comm);

  OpBuilder elseBuilder = ifOp.getElseBodyBuilder(b.getListener());
  elseBuilder.create<mpi::RecvOp>(loc, retVal, buf, tag, rootRank, comm);
}

LogicalResult
generateBroadcastCommunication(OpBuilder &rewriter, Location loc,
                               SmallVectorImpl<Value> &toBroadcast, Value rank,
                               Value rootRank, Value comm, Type retVal,
                               Value tag, Value numRanks) {
  if (toBroadcast.empty())
    return success();

  struct Entry {
    Value direct;
    Value base;
    SmallVector<int64_t> offsets, sizes, baseShape;
    bool mergeable = false;
    bool modified = false;
  };

  SmallVector<Entry> entries;
  for (Value v : toBroadcast) {
    Entry e;
    e.direct = v;
    bool unit = true;
    e.mergeable =
        getStaticSubview(v, e.base, e.offsets, e.sizes, e.baseShape, unit) &&
        unit;
    entries.push_back(std::move(e));
  }

  // Merge regions of one base buffer that are identical, or adjacent along a
  // single dim with a contiguous union.
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t a = 0; a < entries.size() && !changed; ++a) {
      for (size_t b = 0; b < entries.size() && !changed; ++b) {
        if (a == b || !entries[a].mergeable || !entries[b].mergeable ||
            entries[a].base != entries[b].base)
          continue;
        Entry &ea = entries[a];
        Entry &eb = entries[b];
        int64_t k = -1;
        bool ok = true;
        for (size_t d = 0; d < ea.sizes.size(); ++d) {
          if (ea.offsets[d] == eb.offsets[d] && ea.sizes[d] == eb.sizes[d])
            continue;
          if (k == -1 && ea.offsets[d] + ea.sizes[d] == eb.offsets[d])
            k = d;
          else {
            ok = false;
            break;
          }
        }
        if (!ok)
          continue;
        if (k >= 0) {
          // MPI sends the merged region as one contiguous block: two half
          // rows of adjacent rows are each contiguous, but together they
          // are not. Such regions are broadcast one by one.
          SmallVector<int64_t> merged = ea.sizes;
          merged[k] += eb.sizes[k];
          if (!isContiguousRegion(ea.offsets, merged, ea.baseShape))
            continue;
          ea.sizes = std::move(merged);
          ea.modified = true;
        }
        entries.erase(entries.begin() + b);
        changed = true;
      }
    }
  }

  for (Entry &e : entries) {
    Value buf = e.direct;
    if (e.mergeable && e.modified) {
      SmallVector<OpFoldResult> offs, szs, strs;
      for (size_t d = 0; d < e.sizes.size(); ++d) {
        offs.push_back(rewriter.getIndexAttr(e.offsets[d]));
        szs.push_back(rewriter.getIndexAttr(e.sizes[d]));
        strs.push_back(rewriter.getIndexAttr(1));
      }
      buf = rewriter.create<memref::SubViewOp>(loc, e.base, offs, szs, strs);
    }
    if (failed(checkContiguousForMPI(rewriter, loc, buf)))
      return failure();
    emitBroadcastOfRegion(rewriter, loc, buf, rank, rootRank, comm, retVal, tag,
                          numRanks);
  }
  return success();
}
