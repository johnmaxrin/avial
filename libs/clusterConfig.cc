#include "includes/clusterConfig.h"
#include "includes/json.hpp"

#include "mlir/IR/Builders.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/MemoryBuffer.h"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <set>

using namespace mlir;

// Measured rates never contribute to device identity or the runtime node ABI.
static DictionaryAttr profileAttr(OpBuilder &builder, const Profile &profile,
                                  const Profile &network = {}) {
  NamedAttrList attrs;
  for (const auto &[name, value] : profile) {
    if (auto *rate = std::get_if<double>(&value))
      attrs.set(name, builder.getF64FloatAttr(*rate));
    else if (auto *count = std::get_if<int64_t>(&value))
      attrs.set(name, builder.getI64IntegerAttr(*count));
    else
      attrs.set(name, builder.getBoolAttr(std::get<bool>(value)));
  }
  if (!network.empty())
    attrs.set("network", profileAttr(builder, network));
  return attrs.getDictionary(builder.getContext());
}

static void attachProfiles(ModuleOp module, const SystemTopology &topology,
                           OpBuilder &builder) {
  // A second topology attachment must not reuse data from a former target.
  for (StringRef key : {"dhir.machine", "dhir.network", "dhir.node_profiles"})
    module->removeAttr(key);
  if (!topology.machine.empty())
    module->setAttr("dhir.machine", profileAttr(builder, topology.machine));
  if (!topology.network.empty())
    module->setAttr("dhir.network", profileAttr(builder, topology.network));
  SmallVector<Attribute> profiles;
  bool any = false;
  for (const std::string &id : topology.cluster.node_ids) {
    const NodeInfo &node = topology.nodes.at(id);
    any |= !node.profile.empty() || !node.network.empty();
    // Keep profiles in logical device order when GPUs share one node.
    profiles.append(std::max<size_t>(node.gpus.size(), 1),
                    profileAttr(builder, node.profile, node.network));
  }
  if (any)
    module->setAttr("dhir.node_profiles", builder.getArrayAttr(profiles));
}

void attachDLTISpec(ModuleOp module, const SystemTopology &topology) {
  OpBuilder builder(module.getContext());
  auto entry = [&](StringRef key, Attribute value) -> DataLayoutEntryInterface {
    return DataLayoutEntryAttr::get(builder.getStringAttr(key), value);
  };

  attachProfiles(module, topology, builder);
  SmallVector<Attribute> deviceAttrs;
  for (const std::string &nodeID : topology.cluster.node_ids) {
    const NodeInfo &node = topology.nodes.at(nodeID);

    SmallVector<Attribute> gpuArchs;
    SmallVector<Attribute> gpuIDs;
    for (const GPUInfo &gpu : node.gpus) {
      gpuArchs.push_back(builder.getStringAttr(gpu.arch));
      gpuIDs.push_back(builder.getI32IntegerAttr(gpu.id));
    }

    // Each GPU of a node with several is a device, run by a rank of its own:
    // MLIR's CUDA wrappers use one GPU per process. The devices keep the node's
    // GPU count, by which the runtime matches ranks to them.
    size_t numDevices = std::max<size_t>(node.gpus.size(), 1);
    for (size_t i = 0; i < numDevices; ++i) {
      std::string deviceID = nodeID;
      if (numDevices > 1)
        deviceID += ":gpu" + std::to_string(i);
      deviceAttrs.push_back(TargetDeviceSpecAttr::get(
          module.getContext(),
          {entry("type", builder.getStringAttr("node")),
           entry("arch", builder.getStringAttr(node.cpu_arch)),
           entry("cost", builder.getF32FloatAttr(node.cost)),
           entry("node_id", builder.getStringAttr(deviceID)),
           entry("gpu_count", builder.getI32IntegerAttr(node.gpus.size())),
           entry("gpu_arch", builder.getArrayAttr(gpuArchs)),
           // The config's GPU ids, for reference: no pass or runtime library
           // reads them.
           entry("gpu_id", builder.getArrayAttr(gpuIDs))}));
    }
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

// Normalize the two calibration writers to the same keys as the report.
// Store only supplied fields, including zero latencies. A missing field can
// then inherit a machine default without losing a measured zero.
using Error = std::optional<std::string>;

Error decodeNetwork(const json &object, Profile &profile) {
  if (!object.is_object())
    return "'network' must be an object";
  for (const auto &[name, value] : object.items()) {
    if (name == "is_root") {
      if (!value.is_boolean())
        return "'network.is_root' must be a boolean";
      profile[name] = value.get<bool>();
      continue;
    }
    if (name != "alpha_seconds" && name != "beta_seconds_per_byte" &&
        name != "barrier_seconds" && name != "bandwidth_byte_per_second")
      return "unknown key '" + name + "' in 'network'";
    // A zero fitted slope has no finite reciprocal. The writer uses null.
    if (name == "bandwidth_byte_per_second" && value.is_null())
      continue;
    if (!value.is_number() || !std::isfinite(value.get<double>()) ||
        value.get<double>() < 0)
      return "'network." + name + "' must be a finite non-negative number";
    profile[name] = value.get<double>();
  }
  return std::nullopt;
}

StringRef profileKey(StringRef key, bool node) {
  if (node)
    return llvm::StringSwitch<StringRef>(key)
        .Case("bandwidth", "bandwidth")
        .Case("compute_rate_strided", "R_strided")
        .Cases({"compute_rate_dram_serial", "compute_rate_strided_serial"},
               "R_strided_serial")
        .Case("compute_rate_contiguous", "R_contiguous")
        .Case("compute_rate_contiguous_serial", "R_contiguous_serial")
        .Cases({"compute_rate_scalar", "compute_rate_l1"}, "R_l1")
        .Case("compute_rate_l1_serial", "R_l1_serial")
        .Case("compute_rate_llc", "R_llc")
        .Case("compute_rate_llc_serial", "R_llc_serial")
        .Case("omp_entry_latency", "h_parallel_entry")
        .Case("omp_first_entry_latency", "h_first_parallel_entry")
        .Default("");
  return llvm::StringSwitch<StringRef>(key)
      .Cases({"R_strided", "R_flop_per_second"}, "R_strided")
      .Cases({"R_dram_serial", "R_strided_serial"}, "R_strided_serial")
      .Cases({"R_contiguous", "R_contiguous_flop_per_second"}, "R_contiguous")
      .Case("R_contiguous_serial", "R_contiguous_serial")
      .Cases({"R_l1", "R_scalar", "R_scalar_flop_per_second"}, "R_l1")
      .Case("R_l1_serial", "R_l1_serial")
      .Case("R_llc", "R_llc")
      .Case("R_llc_serial", "R_llc_serial")
      .Cases({"h_parallel_entry", "h_parallel_entry_seconds"},
             "h_parallel_entry")
      .Cases({"h_first_parallel_entry", "h_first_parallel_entry_seconds"},
             "h_first_parallel_entry")
      .Case("B_byte_per_second", "memory_bandwidth")
      .Case("c_seconds", "overhead")
      .Default("");
}

Error decodeProfile(const json &object, Profile &out, bool node) {
  if (!object.is_object())
    return "'machine' must be an object";
  for (const auto &[name, value] : object.items()) {
    if (node && (name == "cpu_arch" || name == "gpus" || name == "cost" ||
                 name == "network"))
      continue;
    if (name == "calibrated") {
      if (!value.is_boolean())
        return "'calibrated' must be a boolean";
      out[name] = value.get<bool>();
      continue;
    }
    if (name == "threads" || name == "memory_bytes" || name == "l1_bytes" ||
        name == "llc_bytes") {
      if (!value.is_number_integer() || value.get<int64_t>() <= 0 ||
          (name == "threads" && value.get<int64_t>() > INT32_MAX))
        return "'" + name + "' must be a positive integer in range";
      out[name] = value.get<int64_t>();
      continue;
    }
    StringRef key =
        llvm::StringSwitch<StringRef>(name)
            .Cases({"r_l1_ratio", "R_l1_ratio"}, "R_l1_ratio")
            .Cases({"r_llc_ratio", "R_llc_ratio"}, "R_llc_ratio")
            .Cases({"r_contiguous_ratio", "R_contiguous_ratio"},
                   "R_contiguous_ratio")
            .Cases({"memory_bandwidth", "overhead", "strided_flop_threshold"},
                   name)
            .Default(profileKey(name, node));
    if (key.empty())
      return "unknown key '" + name + "'";
    if (!value.is_number() || !std::isfinite(value.get<double>()) ||
        value.get<double>() < 0)
      return "'" + name + "' must be a finite non-negative number";
    double number = value.get<double>();
    if (key == "strided_flop_threshold" && number > 1)
      return "'strided_flop_threshold' must be between 0 and 1";
    auto [it, inserted] = out.emplace(key.str(), number);
    if (!inserted && std::get<double>(it->second) != number)
      return "conflicting values for '" + key.str() + "'";
  }
  return std::nullopt;
}

std::optional<std::string> decodeNode(const json &node, NodeInfo &out) {
  if (!node.is_object())
    return std::string("must be an object");
  if (auto error = decodeProfile(node, out.profile, /*node=*/true))
    return error;
  if (auto network = node.find("network"); network != node.end())
    if (auto error = decodeNetwork(*network, out.network))
      return error;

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
           std::to_string(seen.size()) +
           "): it counts nodes, not MPI ranks or GPUs";

  if (auto machine = config.find("machine"); machine != config.end())
    if (auto error = decodeProfile(*machine, out.machine, /*node=*/false))
      return "machine: " + *error;
  if (auto network = config.find("network"); network != config.end())
    if (auto error = decodeNetwork(*network, out.network))
      return error;
  if (auto flag = config.find("calibrated");
      flag != config.end() && !flag->is_boolean())
    return "'calibrated' must be a boolean";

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
