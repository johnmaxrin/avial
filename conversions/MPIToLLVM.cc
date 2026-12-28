//===- MPIToLLVM.cpp - MPI to LLVM dialect conversion ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

//
// Copyright (C) by Argonne National Laboratory
//    See COPYRIGHT in top-level directory
//    of MPICH source repository.
//

#include "mlir/Conversion/MPIToLLVM/MPIToLLVM.h"
#include "mlir/Conversion/ConvertToLLVM/ToLLVMInterface.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/MPI/IR/MPI.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/StringExtras.h"
#include <memory>

#include "includes/memrefLayout.h"

using namespace mlir;

namespace {

template <typename Op, typename... Args>
static Op getOrDefineGlobal(ModuleOp moduleOp, const Location loc,
                            ConversionPatternRewriter &rewriter, StringRef name,
                            Args &&...args) {
  Op ret;
  if (!(ret = moduleOp.lookupSymbol<Op>(name))) {
    ConversionPatternRewriter::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(moduleOp.getBody());
    ret = rewriter.template create<Op>(loc, std::forward<Args>(args)...);
  }
  return ret;
}

static LLVM::LLVMFuncOp getOrDefineFunction(ModuleOp moduleOp,
                                            const Location loc,
                                            ConversionPatternRewriter &rewriter,
                                            StringRef name,
                                            LLVM::LLVMFunctionType type) {
  return getOrDefineGlobal<LLVM::LLVMFuncOp>(
      moduleOp, loc, rewriter, name, name, type, LLVM::Linkage::External);
}

// Returns the address of the first element (the memref offset applied) and the
// element count, an i64. Assumes contiguous row-major storage after the offset.
std::pair<Value, Value> getRawPtrAndSize(const Location loc,
                                         ConversionPatternRewriter &rewriter,
                                         Value memRef, Type elType) {
  Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
  Value dataPtr =
      rewriter.create<LLVM::ExtractValueOp>(loc, ptrType, memRef, 1);
  Value offset = rewriter.create<LLVM::ExtractValueOp>(
      loc, rewriter.getI64Type(), memRef, 2);
  Value resPtr =
      rewriter.create<LLVM::GEPOp>(loc, ptrType, elType, dataPtr, offset);
  // A rank-0 descriptor has no sizes array: it holds one element. The count is
  // built in the LLVM dialect, the only one legal where this runs.
  auto descriptorType = cast<LLVM::LLVMStructType>(memRef.getType());
  if (descriptorType.getBody().size() <= 3)
    return {resPtr,
            rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI64Type(), 1)};
  auto sizesType = cast<LLVM::LLVMArrayType>(descriptorType.getBody()[3]);
  const unsigned rank = sizesType.getNumElements();
  Value total = rewriter.create<LLVM::ExtractValueOp>(loc, memRef,
                                                      ArrayRef<int64_t>{3, 0});
  for (unsigned dim = 1; dim < rank; ++dim) {
    Value extent = rewriter.create<LLVM::ExtractValueOp>(
        loc, memRef, ArrayRef<int64_t>{3, static_cast<int64_t>(dim)});
    total = rewriter.create<LLVM::MulOp>(loc, total, extent);
  }
  return {resPtr, total};
}

static LogicalResult checkContiguousMemRef(Operation *op, MemRefType type) {
  // A layout the type does not decide is checked when the program runs
  // (getMPIBuffer).
  if (getContiguity(type) == Contiguity::NonContiguous)
    return op->emitError(
        "non-contiguous strided memref is not supported in MPI lowering");
  // A dynamic shape is checked when the program runs (getMPIBuffer).
  if (type.hasStaticShape() && !llvm::is_contained(type.getShape(), 0)) {
    int64_t count = 1;
    for (int64_t size : type.getShape()) {
      if (size > std::numeric_limits<int32_t>::max() / count)
        return op->emitError(
            "memref has more elements than an MPI count (int32) can hold");
      count *= size;
    }
  }
  return success();
}

/// Returns the type whose MPI datatype is used to transfer elements of
/// `elemType`, or fails with a diagnostic on `op`. The result is one of f32,
/// f64 or an 8/16/32/64-bit integer, which MPIImplTraits::getDataType maps.
/// Other supported types move as integers of the same storage size:
///  - i1 as uint8: LLVM gives i1 a one-byte alloc size, and the size of
///    MPI_C_BOOL is implementation-defined;
///  - index as a signless integer of the converter's index bitwidth;
///  - f16 and bf16 as uint16: core MPI has no 16-bit float datatype.
/// That is exact for data movement; checkReduction restricts reductions.
static FailureOr<Type> getTransferType(Operation *op, Type elemType,
                                       const LLVMTypeConverter &converter) {
  MLIRContext *ctx = elemType.getContext();
  if (elemType.isF32() || elemType.isF64())
    return elemType;
  if (elemType.isF16() || elemType.isBF16())
    return Type(IntegerType::get(ctx, 16, IntegerType::Unsigned));
  Type intType = elemType;
  if (elemType.isIndex())
    intType = IntegerType::get(ctx, converter.getIndexTypeBitwidth());
  if (intType.isInteger(1))
    return Type(IntegerType::get(ctx, 8, IntegerType::Unsigned));
  if (intType.isInteger(8) || intType.isInteger(16) || intType.isInteger(32) ||
      intType.isInteger(64))
    return intType;
  return op->emitError("element type ")
         << elemType << " has no MPI datatype in MPI lowering";
}

/// Whether MPI's predefined reduction `kind` gives the right result on elements
/// of `elemType` moved as getTransferType says. Reductions act on the MPI
/// datatype, so:
///  - f16 and bf16 (moved as uint16) cannot be reduced at all;
///  - i1 (moved as uint8) supports only the logical and bitwise operations: a
///    byte sum of 0/1 values is a count, not i1 addition;
///  - MINLOC and MAXLOC need pair datatypes, REPLACE exists only for one-sided
///    accumulates, and OP_NULL is not an operation.
static bool isSupportedReduction(Type elemType, mpi::MPI_ReductionOpEnum kind) {
  using Kind = mpi::MPI_ReductionOpEnum;
  switch (kind) {
  case Kind::MPI_SUM:
  case Kind::MPI_PROD:
  case Kind::MPI_MAX:
  case Kind::MPI_MIN:
    return elemType.isF32() || elemType.isF64() ||
           (elemType.isIntOrIndex() && !elemType.isInteger(1));
  case Kind::MPI_LAND:
  case Kind::MPI_LOR:
  case Kind::MPI_LXOR:
  case Kind::MPI_BAND:
  case Kind::MPI_BOR:
  case Kind::MPI_BXOR:
    return elemType.isIntOrIndex();
  case Kind::MPI_OP_NULL:
  case Kind::MPI_MINLOC:
  case Kind::MPI_MAXLOC:
  case Kind::MPI_REPLACE:
    return false;
  }
  llvm_unreachable("unknown MPI reduction kind");
}

/// Fails with a diagnostic on `op` unless isSupportedReduction holds.
static LogicalResult checkReduction(Operation *op, Type elemType,
                                    mpi::MPI_ReductionOpEnum kind) {
  if (isSupportedReduction(elemType, kind))
    return success();
  return op->emitError("reduction ")
         << mpi::stringifyMPI_ReductionOpEnum(kind) << " on element type "
         << elemType << " is not supported in MPI lowering";
}

/// When lowering the mpi dialect to functions calls certain details
/// differ between various MPI implementations. This class will provide
/// these in a generic way, depending on the MPI implementation that got
/// selected by the DLTI attribute on the module (see MPIImplResolver).
class MPIImplTraits {
  ModuleOp moduleOp;

public:
  explicit MPIImplTraits(ModuleOp moduleOp) : moduleOp(moduleOp) {}

  virtual ~MPIImplTraits() = default;

  ModuleOp getModuleOp() { return moduleOp; }

  /// Gets or creates MPI_COMM_WORLD as a Value.
  /// Different MPI implementations have different communicator types.
  /// Using i64 as a portable, intermediate type.
  /// Appropriate cast needs to take place before calling MPI functions.
  virtual Value getCommWorld(const Location loc,
                             ConversionPatternRewriter &rewriter) = 0;

  /// Type converter provides i64 type for communicator type.
  /// Converts to native type, which might be ptr or int or whatever.
  virtual Value castComm(const Location loc,
                         ConversionPatternRewriter &rewriter, Value comm) = 0;

  /// The inverse of castComm: converts a communicator of the native type,
  /// such as one MPI_Comm_split returned, to the i64 carrier.
  virtual Value uncastComm(const Location loc,
                           ConversionPatternRewriter &rewriter, Value comm) = 0;

  /// Get the MPI_STATUS_IGNORE value (typically a pointer type).
  virtual intptr_t getStatusIgnore() = 0;

  /// Get the MPI_IN_PLACE value (void *).
  virtual void *getInPlace() = 0;

  /// Gets or creates the MPI datatype for `type`, which must be a type
  /// getTransferType returns.
  virtual Value getDataType(const Location loc,
                            ConversionPatternRewriter &rewriter, Type type) = 0;

  /// Gets or creates an MPI_Op value which corresponds to the given
  /// enum value.
  virtual Value getMPIOp(const Location loc,
                         ConversionPatternRewriter &rewriter,
                         mlir::mpi::MPI_ReductionOpEnum opAttr) = 0;
};

//===----------------------------------------------------------------------===//
// Implementation details for MPICH ABI compatible MPI implementations
//===----------------------------------------------------------------------===//

class MPICHImplTraits : public MPIImplTraits {
  static constexpr int MPI_FLOAT = 0x4c00040a;
  static constexpr int MPI_DOUBLE = 0x4c00080b;
  static constexpr int MPI_INT8_T = 0x4c000137;
  static constexpr int MPI_INT16_T = 0x4c000238;
  static constexpr int MPI_INT32_T = 0x4c000439;
  static constexpr int MPI_INT64_T = 0x4c00083a;
  static constexpr int MPI_UINT8_T = 0x4c00013b;
  static constexpr int MPI_UINT16_T = 0x4c00023c;
  static constexpr int MPI_UINT32_T = 0x4c00043d;
  static constexpr int MPI_UINT64_T = 0x4c00083e;
  static constexpr int MPI_MAX = 0x58000001;
  static constexpr int MPI_MIN = 0x58000002;
  static constexpr int MPI_SUM = 0x58000003;
  static constexpr int MPI_PROD = 0x58000004;
  static constexpr int MPI_LAND = 0x58000005;
  static constexpr int MPI_BAND = 0x58000006;
  static constexpr int MPI_LOR = 0x58000007;
  static constexpr int MPI_BOR = 0x58000008;
  static constexpr int MPI_LXOR = 0x58000009;
  static constexpr int MPI_BXOR = 0x5800000a;
  static constexpr int MPI_MINLOC = 0x5800000b;
  static constexpr int MPI_MAXLOC = 0x5800000c;
  static constexpr int MPI_REPLACE = 0x5800000d;
  static constexpr int MPI_OP_NULL = 0x18000000;

public:
  using MPIImplTraits::MPIImplTraits;

  ~MPICHImplTraits() override = default;

  Value getCommWorld(const Location loc,
                     ConversionPatternRewriter &rewriter) override {
    static constexpr int MPI_COMM_WORLD = 0x44000000;
    return rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI64Type(),
                                             MPI_COMM_WORLD);
  }

  Value castComm(const Location loc, ConversionPatternRewriter &rewriter,
                 Value comm) override {
    return rewriter.create<LLVM::TruncOp>(loc, rewriter.getI32Type(), comm);
  }

  Value uncastComm(const Location loc, ConversionPatternRewriter &rewriter,
                   Value comm) override {
    return rewriter.create<LLVM::SExtOp>(loc, rewriter.getI64Type(), comm);
  }

  intptr_t getStatusIgnore() override { return 1; }

  void *getInPlace() override { return reinterpret_cast<void *>(-1); }

  Value getDataType(const Location loc, ConversionPatternRewriter &rewriter,
                    Type type) override {
    int32_t mtype = 0;
    if (type.isF32())
      mtype = MPI_FLOAT;
    else if (type.isF64())
      mtype = MPI_DOUBLE;
    else if (type.isInteger(64) && !type.isUnsignedInteger())
      mtype = MPI_INT64_T;
    else if (type.isInteger(64))
      mtype = MPI_UINT64_T;
    else if (type.isInteger(32) && !type.isUnsignedInteger())
      mtype = MPI_INT32_T;
    else if (type.isInteger(32))
      mtype = MPI_UINT32_T;
    else if (type.isInteger(16) && !type.isUnsignedInteger())
      mtype = MPI_INT16_T;
    else if (type.isInteger(16))
      mtype = MPI_UINT16_T;
    else if (type.isInteger(8) && !type.isUnsignedInteger())
      mtype = MPI_INT8_T;
    else if (type.isInteger(8))
      mtype = MPI_UINT8_T;
    else
      llvm_unreachable(
          "getTransferType returns only types with an MPI datatype");
    return rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI32Type(), mtype);
  }

  Value getMPIOp(const Location loc, ConversionPatternRewriter &rewriter,
                 mpi::MPI_ReductionOpEnum opAttr) override {
    int32_t op = MPI_OP_NULL;
    switch (opAttr) {
    case mpi::MPI_ReductionOpEnum::MPI_OP_NULL:
      op = MPI_OP_NULL;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_MAX:
      op = MPI_MAX;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_MIN:
      op = MPI_MIN;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_SUM:
      op = MPI_SUM;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_PROD:
      op = MPI_PROD;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_LAND:
      op = MPI_LAND;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_BAND:
      op = MPI_BAND;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_LOR:
      op = MPI_LOR;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_BOR:
      op = MPI_BOR;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_LXOR:
      op = MPI_LXOR;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_BXOR:
      op = MPI_BXOR;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_MINLOC:
      op = MPI_MINLOC;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_MAXLOC:
      op = MPI_MAXLOC;
      break;
    case mpi::MPI_ReductionOpEnum::MPI_REPLACE:
      op = MPI_REPLACE;
      break;
    }
    return rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI32Type(), op);
  }
};

//===----------------------------------------------------------------------===//
// Implementation details for OpenMPI
//===----------------------------------------------------------------------===//
class OMPIImplTraits : public MPIImplTraits {
  LLVM::GlobalOp getOrDefineExternalStruct(const Location loc,
                                           ConversionPatternRewriter &rewriter,
                                           StringRef name,
                                           LLVM::LLVMStructType type) {

    return getOrDefineGlobal<LLVM::GlobalOp>(
        getModuleOp(), loc, rewriter, name, type, /*isConstant=*/false,
        LLVM::Linkage::External, name,
        /*value=*/Attribute(), /*alignment=*/0, 0);
  }

public:
  using MPIImplTraits::MPIImplTraits;

  ~OMPIImplTraits() override = default;

  Value getCommWorld(const Location loc,
                     ConversionPatternRewriter &rewriter) override {
    auto context = rewriter.getContext();
    // get external opaque struct pointer type
    auto commStructT =
        LLVM::LLVMStructType::getOpaque("ompi_communicator_t", context);
    StringRef name = "ompi_mpi_comm_world";

    // make sure global op definition exists
    getOrDefineExternalStruct(loc, rewriter, name, commStructT);

    // get address of symbol
    auto comm = rewriter.create<LLVM::AddressOfOp>(
        loc, LLVM::LLVMPointerType::get(context),
        SymbolRefAttr::get(context, name));
    return rewriter.create<LLVM::PtrToIntOp>(loc, rewriter.getI64Type(), comm);
  }

  Value castComm(const Location loc, ConversionPatternRewriter &rewriter,
                 Value comm) override {
    return rewriter.create<LLVM::IntToPtrOp>(
        loc, LLVM::LLVMPointerType::get(rewriter.getContext()), comm);
  }

  Value uncastComm(const Location loc, ConversionPatternRewriter &rewriter,
                   Value comm) override {
    return rewriter.create<LLVM::PtrToIntOp>(loc, rewriter.getI64Type(), comm);
  }

  intptr_t getStatusIgnore() override { return 0; }

  void *getInPlace() override { return reinterpret_cast<void *>(1); }

  Value getDataType(const Location loc, ConversionPatternRewriter &rewriter,
                    Type type) override {
    StringRef mtype;
    if (type.isF32())
      mtype = "ompi_mpi_float";
    else if (type.isF64())
      mtype = "ompi_mpi_double";
    else if (type.isInteger(64) && !type.isUnsignedInteger())
      mtype = "ompi_mpi_int64_t";
    else if (type.isInteger(64))
      mtype = "ompi_mpi_uint64_t";
    else if (type.isInteger(32) && !type.isUnsignedInteger())
      mtype = "ompi_mpi_int32_t";
    else if (type.isInteger(32))
      mtype = "ompi_mpi_uint32_t";
    else if (type.isInteger(16) && !type.isUnsignedInteger())
      mtype = "ompi_mpi_int16_t";
    else if (type.isInteger(16))
      mtype = "ompi_mpi_uint16_t";
    else if (type.isInteger(8) && !type.isUnsignedInteger())
      mtype = "ompi_mpi_int8_t";
    else if (type.isInteger(8))
      mtype = "ompi_mpi_uint8_t";
    else
      llvm_unreachable(
          "getTransferType returns only types with an MPI datatype");

    auto context = rewriter.getContext();
    // get external opaque struct pointer type
    auto typeStructT =
        LLVM::LLVMStructType::getOpaque("ompi_predefined_datatype_t", context);
    // make sure global op definition exists
    getOrDefineExternalStruct(loc, rewriter, mtype, typeStructT);
    // get address of symbol
    return rewriter.create<LLVM::AddressOfOp>(
        loc, LLVM::LLVMPointerType::get(context),
        SymbolRefAttr::get(context, mtype));
  }

  Value getMPIOp(const Location loc, ConversionPatternRewriter &rewriter,
                 mpi::MPI_ReductionOpEnum opAttr) override {
    StringRef op;
    switch (opAttr) {
    case mpi::MPI_ReductionOpEnum::MPI_OP_NULL:
      op = "ompi_mpi_op_null";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_MAX:
      op = "ompi_mpi_op_max";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_MIN:
      op = "ompi_mpi_op_min";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_SUM:
      op = "ompi_mpi_op_sum";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_PROD:
      op = "ompi_mpi_op_prod";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_LAND:
      op = "ompi_mpi_op_land";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_BAND:
      op = "ompi_mpi_op_band";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_LOR:
      op = "ompi_mpi_op_lor";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_BOR:
      op = "ompi_mpi_op_bor";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_LXOR:
      op = "ompi_mpi_op_lxor";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_BXOR:
      op = "ompi_mpi_op_bxor";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_MINLOC:
      op = "ompi_mpi_op_minloc";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_MAXLOC:
      op = "ompi_mpi_op_maxloc";
      break;
    case mpi::MPI_ReductionOpEnum::MPI_REPLACE:
      op = "ompi_mpi_op_replace";
      break;
    }
    auto context = rewriter.getContext();
    // get external opaque struct pointer type
    auto opStructT =
        LLVM::LLVMStructType::getOpaque("ompi_predefined_op_t", context);
    // make sure global op definition exists
    getOrDefineExternalStruct(loc, rewriter, op, opStructT);
    // get address of symbol
    return rewriter.create<LLVM::AddressOfOp>(
        loc, LLVM::LLVMPointerType::get(context),
        SymbolRefAttr::get(context, op));
  }
};

/// Resolves the "MPI:Implementation" DLTI entry once per module for all the
/// patterns of one conversion, which share it, so that a missing or unknown
/// entry gives one error about the implementation rather than one per MPI op
/// (partial conversion then adds its own error about the first MPI op left
/// unconverted). The entry must be "OpenMPI" or "MPICH": a module lowered for
/// the wrong ABI crashes at its first MPI call, so there is no default.
///
/// The patterns that share a resolver must not outlive one conversion: its
/// cache is keyed by the module's address, which a later module may reuse, and
/// is not thread-safe. dhir-convert-mpi-to-llvm builds its patterns for each
/// run. DHIR does not register MPI's ConvertToLLVM interface, which would let
/// convert-to-llvm keep the patterns across runs (libs/registration.cc).
class MPIImplResolver {
  DenseMap<Operation *, std::unique_ptr<MPIImplTraits>> traits;

  static std::unique_ptr<MPIImplTraits> resolve(ModuleOp moduleOp) {
    // At the module's location: Operation::emitError would print the whole
    // module with the error.
    FailureOr<Attribute> attr =
        dlti::query(moduleOp, {"MPI:Implementation"}, false);
    if (failed(attr)) {
      emitError(moduleOp.getLoc())
          << "the module has MPI ops but no \"MPI:Implementation\" in DLTI "
             "to say which MPI to lower them for: set it to \"OpenMPI\" or "
             "\"MPICH\" (dhir-attach-topology's mpi-impl=openmpi|mpich, or "
             "--mpi-impl=openmpi|mpich with the original interface)";
      return nullptr;
    }
    auto name = dyn_cast<StringAttr>(*attr);
    if (name && name.getValue() == "OpenMPI")
      return std::make_unique<OMPIImplTraits>(moduleOp);
    if (name && name.getValue() == "MPICH")
      return std::make_unique<MPICHImplTraits>(moduleOp);
    emitError(moduleOp.getLoc())
        << "unknown \"MPI:Implementation\" value in DLTI (" << *attr
        << "): expected \"OpenMPI\" or \"MPICH\"";
    return nullptr;
  }

public:
  /// The traits of the MPI implementation of the module that holds `op`, or
  /// null, after one error per module, if its DLTI names none.
  MPIImplTraits *get(Operation *op) {
    auto moduleOp = op->getParentOfType<ModuleOp>();
    auto [it, inserted] = traits.try_emplace(moduleOp);
    if (inserted)
      it->second = resolve(moduleOp);
    return it->second.get();
  }
};

/// A lowering of an MPI op that needs the module's MPI implementation.
template <typename Op>
struct MPIOpLowering : public ConvertOpToLLVMPattern<Op> {
  MPIOpLowering(const LLVMTypeConverter &converter,
                std::shared_ptr<MPIImplResolver> resolver)
      : ConvertOpToLLVMPattern<Op>(converter), resolver(std::move(resolver)) {}

  /// See MPIImplResolver::get.
  MPIImplTraits *getTraits(Operation *op) const { return resolver->get(op); }

private:
  std::shared_ptr<MPIImplResolver> resolver;
};

//===----------------------------------------------------------------------===//
// Call helpers
//===----------------------------------------------------------------------===//

/// Declares `i32 name(<types of args>)` in the module if needed, calls it with
/// `args`, and replaces `op` by the call: an op with an !mpi.retval result
/// gets the MPI return code, an op without results is erased.
static void replaceWithMPICall(Operation *op,
                               ConversionPatternRewriter &rewriter,
                               StringRef name, ValueRange args) {
  Location loc = op->getLoc();
  auto moduleOp = op->getParentOfType<ModuleOp>();
  auto funcType = LLVM::LLVMFunctionType::get(rewriter.getI32Type(),
                                              llvm::to_vector(args.getTypes()));
  LLVM::LLVMFuncOp funcDecl =
      getOrDefineFunction(moduleOp, loc, rewriter, name, funcType);
  auto call = rewriter.create<LLVM::CallOp>(loc, funcDecl, args);
  if (op->getNumResults())
    rewriter.replaceOp(op, call.getResult());
  else
    rewriter.eraseOp(op);
}

/// Materializes an integer-valued MPI handle, such as MPI_IN_PLACE or
/// MPI_STATUS_IGNORE, as an `!llvm.ptr`.
static Value createPtrConstant(Location loc,
                               ConversionPatternRewriter &rewriter,
                               int64_t value) {
  Value i =
      rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI64Type(), value);
  return rewriter.create<LLVM::IntToPtrOp>(
      loc, LLVM::LLVMPointerType::get(rewriter.getContext()), i);
}

/// A stack slot for the value an MPI call writes through a pointer, such as
/// MPI_Comm_rank's rank.
struct OutParam {
  /// The stack pointer before the slot was allocated.
  Value savedStack;
  /// The slot.
  Value ptr;
};

/// Allocates an OutParam of `type` where the MPI op is. Release it with
/// releaseOutParam once its value is loaded: an alloca outside the entry block
/// is freed only when the function returns, so in a loop body each iteration
/// would take more stack.
static OutParam
allocateOutParam(Location loc, ConversionPatternRewriter &rewriter, Type type) {
  Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
  Value savedStack = rewriter.create<LLVM::StackSaveOp>(loc, ptrType);
  Value one = rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI32Type(), 1);
  Value ptr = rewriter.create<LLVM::AllocaOp>(loc, ptrType, type, one);
  return {savedStack, ptr};
}

/// Frees an OutParam's slot.
static void releaseOutParam(Location loc, ConversionPatternRewriter &rewriter,
                            const OutParam &outParam) {
  rewriter.create<LLVM::StackRestoreOp>(loc, outParam.savedStack);
}

//===----------------------------------------------------------------------===//
// InitOpLowering
//===----------------------------------------------------------------------===//

struct InitOpLowering : public ConvertOpToLLVMPattern<mpi::InitOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(mpi::InitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value null = rewriter.create<LLVM::ZeroOp>(
        op.getLoc(), LLVM::LLVMPointerType::get(rewriter.getContext()));
    // int MPI_Init(int *argc, char ***argv)
    replaceWithMPICall(op, rewriter, "MPI_Init", {null, null});
    return success();
  }
};

//===----------------------------------------------------------------------===//
// CommSizeOpLowering
//===----------------------------------------------------------------------===//

struct CommSizeOpLowering : public MPIOpLowering<mpi::CommSizeOp> {
  using MPIOpLowering::MPIOpLowering;

  LogicalResult
  matchAndRewrite(mpi::CommSizeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // get some helper vars
    Location loc = op.getLoc();
    MLIRContext *context = rewriter.getContext();
    Type i32 = rewriter.getI32Type();

    // ptrType `!llvm.ptr`
    Type ptrType = LLVM::LLVMPointerType::get(context);

    // grab a reference to the global module op:
    auto moduleOp = op->getParentOfType<ModuleOp>();

    MPIImplTraits *mpiTraits = getTraits(op);
    if (!mpiTraits)
      return failure();
    // get communicator
    Value comm = mpiTraits->castComm(loc, rewriter, adaptor.getComm());

    // int MPI_Comm_size(MPI_Comm comm, int *size)
    auto rankFuncType =
        LLVM::LLVMFunctionType::get(i32, {comm.getType(), ptrType});
    // get or create function declaration:
    LLVM::LLVMFuncOp initDecl = getOrDefineFunction(
        moduleOp, loc, rewriter, "MPI_Comm_size", rankFuncType);

    // replace with function call
    OutParam size = allocateOutParam(loc, rewriter, i32);
    auto callOp = rewriter.create<LLVM::CallOp>(loc, initDecl,
                                                ValueRange{comm, size.ptr});

    // load the size into a register
    auto loadedRank = rewriter.create<LLVM::LoadOp>(loc, i32, size.ptr);
    releaseOutParam(loc, rewriter, size);

    // if retval is checked, replace uses of retval with the results from the
    // call op
    SmallVector<Value> replacements;
    if (op.getRetval())
      replacements.push_back(callOp.getResult());

    // replace all uses, then erase op
    replacements.push_back(loadedRank.getRes());
    rewriter.replaceOp(op, replacements);

    return success();
  }
};

//===----------------------------------------------------------------------===//
// FinalizeOpLowering
//===----------------------------------------------------------------------===//

struct FinalizeOpLowering : public ConvertOpToLLVMPattern<mpi::FinalizeOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(mpi::FinalizeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // int MPI_Finalize(void)
    replaceWithMPICall(op, rewriter, "MPI_Finalize", {});
    return success();
  }
};

//===----------------------------------------------------------------------===//
// CommWorldOpLowering
//===----------------------------------------------------------------------===//

struct CommWorldOpLowering : public MPIOpLowering<mpi::CommWorldOp> {
  using MPIOpLowering::MPIOpLowering;

  LogicalResult
  matchAndRewrite(mpi::CommWorldOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MPIImplTraits *mpiTraits = getTraits(op);
    if (!mpiTraits)
      return failure();
    // get MPI_COMM_WORLD
    rewriter.replaceOp(op, mpiTraits->getCommWorld(op.getLoc(), rewriter));

    return success();
  }
};

//===----------------------------------------------------------------------===//
// CommSplitOpLowering
//===----------------------------------------------------------------------===//

struct CommSplitOpLowering : public MPIOpLowering<mpi::CommSplitOp> {
  using MPIOpLowering::MPIOpLowering;

  LogicalResult
  matchAndRewrite(mpi::CommSplitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // grab a reference to the global module op:
    auto moduleOp = op->getParentOfType<ModuleOp>();
    MPIImplTraits *mpiTraits = getTraits(op);
    if (!mpiTraits)
      return failure();
    Type i32 = rewriter.getI32Type();
    Type ptrType = LLVM::LLVMPointerType::get(op->getContext());
    Location loc = op.getLoc();

    // get communicator
    Value comm = mpiTraits->castComm(loc, rewriter, adaptor.getComm());
    OutParam newComm = allocateOutParam(loc, rewriter, comm.getType());

    // int MPI_Comm_split(MPI_Comm comm, int color, int key, MPI_Comm * newcomm)
    auto funcType =
        LLVM::LLVMFunctionType::get(i32, {comm.getType(), i32, i32, ptrType});
    // get or create function declaration:
    LLVM::LLVMFuncOp funcDecl = getOrDefineFunction(moduleOp, loc, rewriter,
                                                    "MPI_Comm_split", funcType);

    auto callOp = rewriter.create<LLVM::CallOp>(
        loc, funcDecl,
        ValueRange{comm, adaptor.getColor(), adaptor.getKey(), newComm.ptr});

    // load the communicator, of the native type (a pointer for Open MPI), into
    // a register
    Value res = rewriter.create<LLVM::LoadOp>(loc, comm.getType(), newComm.ptr);
    releaseOutParam(loc, rewriter, newComm);
    res = mpiTraits->uncastComm(loc, rewriter, res);

    // if retval is checked, replace uses of retval with the results from the
    // call op
    SmallVector<Value> replacements;
    if (op.getRetval())
      replacements.push_back(callOp.getResult());

    // replace op
    replacements.push_back(res);
    rewriter.replaceOp(op, replacements);

    return success();
  }
};

//===----------------------------------------------------------------------===//
// BarrierOpLowering
//===----------------------------------------------------------------------===//

struct BarrierOpLowering : public MPIOpLowering<mpi::Barrier> {
  using MPIOpLowering::MPIOpLowering;

  LogicalResult
  matchAndRewrite(mpi::Barrier op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MPIImplTraits *mpiTraits = getTraits(op);
    if (!mpiTraits)
      return failure();
    Value comm = mpiTraits->castComm(op.getLoc(), rewriter, adaptor.getComm());
    // int MPI_Barrier(MPI_Comm comm)
    replaceWithMPICall(op, rewriter, "MPI_Barrier", {comm});
    return success();
  }
};

//===----------------------------------------------------------------------===//
// CommRankOpLowering
//===----------------------------------------------------------------------===//

struct CommRankOpLowering : public MPIOpLowering<mpi::CommRankOp> {
  using MPIOpLowering::MPIOpLowering;

  LogicalResult
  matchAndRewrite(mpi::CommRankOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // get some helper vars
    Location loc = op.getLoc();
    MLIRContext *context = rewriter.getContext();
    Type i32 = rewriter.getI32Type();

    // ptrType `!llvm.ptr`
    Type ptrType = LLVM::LLVMPointerType::get(context);

    // grab a reference to the global module op:
    auto moduleOp = op->getParentOfType<ModuleOp>();

    MPIImplTraits *mpiTraits = getTraits(op);
    if (!mpiTraits)
      return failure();
    // get communicator
    Value comm = mpiTraits->castComm(loc, rewriter, adaptor.getComm());

    // int MPI_Comm_rank(MPI_Comm comm, int *rank)
    auto rankFuncType =
        LLVM::LLVMFunctionType::get(i32, {comm.getType(), ptrType});
    // get or create function declaration:
    LLVM::LLVMFuncOp initDecl = getOrDefineFunction(
        moduleOp, loc, rewriter, "MPI_Comm_rank", rankFuncType);

    // replace with function call
    OutParam rank = allocateOutParam(loc, rewriter, i32);
    auto callOp = rewriter.create<LLVM::CallOp>(loc, initDecl,
                                                ValueRange{comm, rank.ptr});

    // load the rank into a register
    auto loadedRank = rewriter.create<LLVM::LoadOp>(loc, i32, rank.ptr);
    releaseOutParam(loc, rewriter, rank);

    // if retval is checked, replace uses of retval with the results from the
    // call op
    SmallVector<Value> replacements;
    if (op.getRetval())
      replacements.push_back(callOp.getResult());

    // replace all uses, then erase op
    replacements.push_back(loadedRank.getRes());
    rewriter.replaceOp(op, replacements);

    return success();
  }
};

//===----------------------------------------------------------------------===//
// Buffer helpers shared by the communication ops
//===----------------------------------------------------------------------===//

/// Checks that a memref of type `type` can be passed to MPI: its layout is
/// contiguous, its static element count fits MPI's int count, and its element
/// type has an MPI datatype. Returns the transfer type (see getTransferType).
/// Emits no IR, so a pattern can check all its buffers before rewriting.
static FailureOr<Type> checkMPIBuffer(Operation *op, MemRefType type,
                                      const LLVMTypeConverter &converter) {
  if (failed(checkContiguousMemRef(op, type)))
    return failure();
  return getTransferType(op, type.getElementType(), converter);
}

/// How the element counts of a collective's send and receive buffers relate.
enum class CountRelation {
  /// One count for both buffers (allreduce).
  Equal,
  /// The receive buffer holds one send buffer per process (allgather).
  RecvHoldsBlocks,
  /// The send buffer holds one receive buffer per process
  /// (reduce_scatter_block).
  SendHoldsBlocks,
};

/// Checks the send and receive buffers of a collective and returns their common
/// transfer type. Both must pass checkMPIBuffer and have one element type.
/// Unless `allowSameBuffer`, they must not be the same memref, since MPI
/// forbids aliased buffers; aliasing through distinct views is not detected.
/// With static shapes, their element counts must relate as `relation` says. The
/// number of processes is known only at run time, so for the block relations
/// this checks that the whole buffer is a multiple of the block, and
/// emitCountCheck checks the exact count when the program runs.
static FailureOr<Type>
checkCollectiveBuffers(Operation *op, Value sendbuf, Value recvbuf,
                       CountRelation relation, bool allowSameBuffer,
                       const LLVMTypeConverter &converter) {
  auto sendType = cast<MemRefType>(sendbuf.getType());
  auto recvType = cast<MemRefType>(recvbuf.getType());
  if (sendType.getElementType() != recvType.getElementType())
    return op->emitError("send and receive buffers differ in element type (")
           << sendType.getElementType() << ", " << recvType.getElementType()
           << ") in MPI lowering";
  FailureOr<Type> transferType = checkMPIBuffer(op, sendType, converter);
  if (failed(transferType) || failed(checkMPIBuffer(op, recvType, converter)))
    return failure();
  if (sendbuf == recvbuf && !allowSameBuffer)
    return op->emitError("send and receive buffers are the same memref, which "
                         "MPI does not allow for this operation");
  if (!sendType.hasStaticShape() || !recvType.hasStaticShape())
    return transferType;

  int64_t sendCount = sendType.getNumElements();
  int64_t recvCount = recvType.getNumElements();
  auto isMultiple = [](int64_t whole, int64_t block) {
    return block == 0 ? whole == 0 : whole % block == 0;
  };
  switch (relation) {
  case CountRelation::Equal:
    if (sendCount != recvCount)
      return op->emitError("send and receive buffers differ in element count (")
             << sendCount << ", " << recvCount << ") in MPI lowering";
    break;
  case CountRelation::RecvHoldsBlocks:
    if (!isMultiple(recvCount, sendCount))
      return op->emitError("receive buffer (")
             << recvCount << " elements) is not a multiple of the send buffer ("
             << sendCount << " elements) in MPI lowering";
    break;
  case CountRelation::SendHoldsBlocks:
    if (!isMultiple(sendCount, recvCount))
      return op->emitError("send buffer (")
             << sendCount
             << " elements) is not a multiple of the receive buffer ("
             << recvCount << " elements) in MPI lowering";
    break;
  }
  return transferType;
}

//===----------------------------------------------------------------------===//
// Run-time checks
//===----------------------------------------------------------------------===//

/// Returns the address of the NUL-terminated string constant `value`, defined
/// once in the module as the internal global `name`.
static Value getStringConstant(Location loc,
                               ConversionPatternRewriter &rewriter,
                               ModuleOp moduleOp, StringRef name,
                               StringRef value) {
  std::string data = (value + Twine('\0')).str();
  auto type = LLVM::LLVMArrayType::get(rewriter.getI8Type(), data.size());
  getOrDefineGlobal<LLVM::GlobalOp>(moduleOp, loc, rewriter, name, type,
                                    /*isConstant=*/true,
                                    LLVM::Linkage::Internal, name,
                                    rewriter.getStringAttr(data));
  MLIRContext *ctx = rewriter.getContext();
  return rewriter.create<LLVM::AddressOfOp>(
      loc, LLVM::LLVMPointerType::get(ctx), SymbolRefAttr::get(ctx, name));
}

/// Emits, at the rewriter's insertion point, code that prints `format` with
/// `args` to stderr (format global `formatName`), calls MPI_Abort on `comm`
/// and ends the block. As MPICH's MPI_Abort may return while its launcher is
/// still stopping the ranks, the process then ends itself.
static void emitAbort(Location loc, ConversionPatternRewriter &rewriter,
                      ModuleOp moduleOp, Value comm, StringRef formatName,
                      StringRef format, ValueRange args) {
  Type i32 = rewriter.getI32Type();
  Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
  LLVM::LLVMFuncOp abortDecl = getOrDefineFunction(
      moduleOp, loc, rewriter, "MPI_Abort",
      LLVM::LLVMFunctionType::get(i32, {comm.getType(), i32}));
  LLVM::LLVMFuncOp dprintfDecl = getOrDefineFunction(
      moduleOp, loc, rewriter, "dprintf",
      LLVM::LLVMFunctionType::get(i32, {i32, ptrType}, /*isVarArg=*/true));
  SmallVector<Value> dprintfArgs = {
      rewriter.create<LLVM::ConstantOp>(loc, i32, 2),
      getStringConstant(loc, rewriter, moduleOp, formatName, format)};
  llvm::append_range(dprintfArgs, args);
  rewriter.create<LLVM::CallOp>(loc, dprintfDecl, dprintfArgs);
  rewriter.create<LLVM::CallOp>(
      loc, abortDecl,
      ValueRange{comm, rewriter.create<LLVM::ConstantOp>(loc, i32, 1)});
  LLVM::LLVMFuncOp exitDecl = getOrDefineFunction(
      moduleOp, loc, rewriter, "_exit",
      LLVM::LLVMFunctionType::get(
          LLVM::LLVMVoidType::get(rewriter.getContext()), {i32}));
  rewriter.create<LLVM::CallOp>(
      loc, exitDecl,
      ValueRange{rewriter.create<LLVM::ConstantOp>(loc, i32, 1)});
  rewriter.create<LLVM::UnreachableOp>(loc);
}

static constexpr StringLiteral kCountCheckName = "__dhir_mpi_check_count";

/// Returns the module's internal function
///   void __dhir_mpi_check_count(MPI_Comm comm, const char *what,
///                               int64_t actual, int64_t base, bool perProcess)
/// defining it on first use. Unless `actual` equals `base` (times the size of
/// `comm` if `perProcess`), it prints `what` and both counts to stderr and
/// calls MPI_Abort. Keeping the branch in a function leaves the caller
/// straight-line wherever the MPI op sits, and keeps the MPI_Comm_size
/// out-parameter in a frame of its own, not in a loop body that calls it.
static LLVM::LLVMFuncOp
getOrDefineCountCheck(ModuleOp moduleOp, Location loc,
                      ConversionPatternRewriter &rewriter, Type commType) {
  if (auto func = moduleOp.lookupSymbol<LLVM::LLVMFuncOp>(kCountCheckName))
    return func;
  MLIRContext *ctx = rewriter.getContext();
  Type i1 = rewriter.getI1Type();
  Type i32 = rewriter.getI32Type();
  Type i64 = rewriter.getI64Type();
  Type ptrType = LLVM::LLVMPointerType::get(ctx);
  LLVM::LLVMFuncOp commSizeDecl = getOrDefineFunction(
      moduleOp, loc, rewriter, "MPI_Comm_size",
      LLVM::LLVMFunctionType::get(i32, {commType, ptrType}));

  ConversionPatternRewriter::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(moduleOp.getBody());
  SmallVector<Type> argTypes = {commType, ptrType, i64, i64, i1};
  auto func = rewriter.create<LLVM::LLVMFuncOp>(
      loc, kCountCheckName,
      LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(ctx), argTypes),
      LLVM::Linkage::Internal);
  Region &body = func.getBody();
  Block *entry = rewriter.createBlock(&body, body.end(), argTypes,
                                      SmallVector<Location>(5, loc));
  Block *mismatch = rewriter.createBlock(&body, body.end());
  Block *match = rewriter.createBlock(&body, body.end());
  Value comm = entry->getArgument(0), what = entry->getArgument(1),
        actual = entry->getArgument(2), base = entry->getArgument(3),
        perProcess = entry->getArgument(4);

  rewriter.setInsertionPointToEnd(entry);
  Value one = rewriter.create<LLVM::ConstantOp>(loc, i32, 1);
  Value sizePtr = rewriter.create<LLVM::AllocaOp>(loc, ptrType, i32, one);
  rewriter.create<LLVM::CallOp>(loc, commSizeDecl, ValueRange{comm, sizePtr});
  Value size = rewriter.create<LLVM::SExtOp>(
      loc, i64, rewriter.create<LLVM::LoadOp>(loc, i32, sizePtr));
  Value factor = rewriter.create<LLVM::SelectOp>(
      loc, perProcess, size, rewriter.create<LLVM::ConstantOp>(loc, i64, 1));
  Value expected = rewriter.create<LLVM::MulOp>(loc, base, factor);
  Value matches = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq,
                                                actual, expected);
  rewriter.create<LLVM::CondBrOp>(loc, matches, match, mismatch);

  rewriter.setInsertionPointToEnd(match);
  rewriter.create<LLVM::ReturnOp>(loc, ValueRange{});

  rewriter.setInsertionPointToEnd(mismatch);
  emitAbort(loc, rewriter, moduleOp, comm, "__dhir_mpi_count_format",
            "error: %s: %lld elements, expected %lld\n",
            ValueRange{what, actual, expected});
  return func;
}

static constexpr StringLiteral kBufferCheckName = "__dhir_mpi_check_buffer";

/// Returns the module's internal function
///   void __dhir_mpi_check_buffer(MPI_Comm comm, const char *what,
///                                int64_t count, bool contiguous)
/// defining it on first use. Unless `contiguous`, it prints that the buffer
/// `what` is not contiguous and calls MPI_Abort; unless `count` fits MPI's int
/// count, it prints `what` and the count and calls MPI_Abort. A function, as
/// for __dhir_mpi_check_count, keeps the caller straight-line.
static LLVM::LLVMFuncOp
getOrDefineBufferCheck(ModuleOp moduleOp, Location loc,
                       ConversionPatternRewriter &rewriter, Type commType) {
  if (auto func = moduleOp.lookupSymbol<LLVM::LLVMFuncOp>(kBufferCheckName))
    return func;
  MLIRContext *ctx = rewriter.getContext();
  Type i1 = rewriter.getI1Type();
  Type i64 = rewriter.getI64Type();
  Type ptrType = LLVM::LLVMPointerType::get(ctx);

  ConversionPatternRewriter::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(moduleOp.getBody());
  SmallVector<Type> argTypes = {commType, ptrType, i64, i1};
  auto func = rewriter.create<LLVM::LLVMFuncOp>(
      loc, kBufferCheckName,
      LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(ctx), argTypes),
      LLVM::Linkage::Internal);
  Region &body = func.getBody();
  Block *entry = rewriter.createBlock(&body, body.end(), argTypes,
                                      SmallVector<Location>(4, loc));
  Block *scattered = rewriter.createBlock(&body, body.end());
  Block *contiguous = rewriter.createBlock(&body, body.end());
  Block *tooLarge = rewriter.createBlock(&body, body.end());
  Block *fits = rewriter.createBlock(&body, body.end());
  Value comm = entry->getArgument(0), what = entry->getArgument(1),
        count = entry->getArgument(2), isContiguous = entry->getArgument(3);

  rewriter.setInsertionPointToEnd(entry);
  rewriter.create<LLVM::CondBrOp>(loc, isContiguous, contiguous, scattered);

  rewriter.setInsertionPointToEnd(scattered);
  emitAbort(loc, rewriter, moduleOp, comm, "__dhir_mpi_layout_format",
            "error: %s is not contiguous in memory, as MPI needs\n",
            ValueRange{what});

  rewriter.setInsertionPointToEnd(contiguous);
  Value intMax = rewriter.create<LLVM::ConstantOp>(
      loc, i64, std::numeric_limits<int32_t>::max());
  Value isTooLarge = rewriter.create<LLVM::ICmpOp>(
      loc, LLVM::ICmpPredicate::sgt, count, intMax);
  rewriter.create<LLVM::CondBrOp>(loc, isTooLarge, tooLarge, fits);

  rewriter.setInsertionPointToEnd(tooLarge);
  emitAbort(loc, rewriter, moduleOp, comm, "__dhir_mpi_size_format",
            "error: %s: %lld elements, more than an MPI count (int) holds\n",
            ValueRange{what, count});

  rewriter.setInsertionPointToEnd(fits);
  rewriter.create<LLVM::ReturnOp>(loc, ValueRange{});
  return func;
}

/// Emits a call that aborts the job unless the i64 count `actual` equals the
/// i64 count `base`, times the size of `comm` if `perProcess`. `what`, stored
/// as the global `whatName`, states the rule in the error message.
static void emitCountCheck(Location loc, ConversionPatternRewriter &rewriter,
                           ModuleOp moduleOp, Value comm, StringRef whatName,
                           StringRef what, Value actual, Value base,
                           bool perProcess) {
  LLVM::LLVMFuncOp check =
      getOrDefineCountCheck(moduleOp, loc, rewriter, comm.getType());
  Value whatPtr = getStringConstant(loc, rewriter, moduleOp, whatName, what);
  Value perProcessFlag =
      rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI1Type(), perProcess);
  rewriter.create<LLVM::CallOp>(
      loc, check, ValueRange{comm, whatPtr, actual, base, perProcessFlag});
}

/// Returns an i1 that is true when the strided memref descriptor `descriptor`
/// of rank `rank` is row-major contiguous: each dimension of size other than 1
/// has the stride of the elements after it, or some dimension is empty.
static Value emitIsContiguous(Location loc, ConversionPatternRewriter &rewriter,
                              Value descriptor, int64_t rank) {
  Type i64 = rewriter.getI64Type();
  Value one = rewriter.create<LLVM::ConstantOp>(loc, i64, 1);
  Value zero = rewriter.create<LLVM::ConstantOp>(loc, i64, 0);
  Value ok = rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI1Type(), 1);
  Value empty = rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI1Type(), 0);
  Value expected = one;
  for (int64_t d = rank - 1; d >= 0; --d) {
    Value size = rewriter.create<LLVM::ExtractValueOp>(loc, descriptor,
                                                       ArrayRef<int64_t>{3, d});
    Value stride = rewriter.create<LLVM::ExtractValueOp>(
        loc, descriptor, ArrayRef<int64_t>{4, d});
    Value unitDim =
        rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, size, one);
    Value match = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq,
                                                stride, expected);
    ok = rewriter.create<LLVM::AndOp>(
        loc, ok, rewriter.create<LLVM::OrOp>(loc, unitDim, match));
    empty = rewriter.create<LLVM::OrOp>(
        loc, empty,
        rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, size,
                                      zero));
    expected = rewriter.create<LLVM::MulOp>(loc, expected, size);
  }
  return rewriter.create<LLVM::OrOp>(loc, ok, empty);
}

/// A memref operand prepared for an MPI call.
struct MPIBuffer {
  /// Pointer to the first element, with the memref offset applied.
  Value ptr;
  /// Element count as an i64, for the run-time checks.
  Value count64;
  /// Element count as an i32, MPI's `int count`.
  Value count;
};

/// Returns the data pointer and element count of the memref `ref`, whose
/// lowered descriptor is `adaptedRef`. Check `ref` with checkMPIBuffer first;
/// what its type cannot show is checked when the program runs: a dynamic shape
/// must have a count that fits MPI's int count, and a layout the type does not
/// show to be contiguous (getContiguity) must be, else the job aborts
/// with an error naming the buffer `what`.
/// `comm` (of the native communicator type) is the communicator to abort.
static MPIBuffer getMPIBuffer(Location loc, ConversionPatternRewriter &rewriter,
                              const LLVMTypeConverter &converter,
                              ModuleOp moduleOp, Value comm, Value ref,
                              Value adaptedRef, StringRef what) {
  auto type = cast<MemRefType>(ref.getType());
  // GEP needs an LLVM-compatible element type. index and signed or unsigned
  // integers are not, so step over the converted type.
  Type llvmElemType = converter.convertType(type.getElementType());
  auto [ptr, count64] =
      getRawPtrAndSize(loc, rewriter, adaptedRef, llvmElemType);
  bool checkLayout = getContiguity(type) != Contiguity::Contiguous;
  if (!type.hasStaticShape() || checkLayout) {
    LLVM::LLVMFuncOp check =
        getOrDefineBufferCheck(moduleOp, loc, rewriter, comm.getType());
    Value isContiguous =
        checkLayout
            ? emitIsContiguous(loc, rewriter, adaptedRef, type.getRank())
            : rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI1Type(), 1);
    // The global's name is `what` with every other character an underscore.
    std::string whatName = "__dhir_mpi_what_";
    for (char c : what)
      whatName += llvm::isAlnum(c) ? c : '_';
    Value whatPtr = getStringConstant(loc, rewriter, moduleOp, whatName, what);
    rewriter.create<LLVM::CallOp>(
        loc, check, ValueRange{comm, whatPtr, count64, isContiguous});
  }
  Value count =
      rewriter.create<LLVM::TruncOp>(loc, rewriter.getI32Type(), count64);
  return {ptr, count64, count};
}

//===----------------------------------------------------------------------===//
// SendOpLowering
//===----------------------------------------------------------------------===//

// Pass a live descriptor to the runtime compiled against the selected MPI.
// Its sizes and strides follow the two pointers and the element offset.
static LogicalResult
lowerStridedTransfer(Operation *op, ConversionPatternRewriter &rewriter,
                     const LLVMTypeConverter &converter, MPIImplTraits &traits,
                     MemRefType type, Value descriptor, Value peer, Value tag,
                     Value comm, bool receive) {
  SmallVector<int64_t> strides;
  int64_t offset;
  if (type.getMemorySpaceAsInt() != 0 ||
      converter.getIndexTypeBitwidth() != 64 ||
      failed(type.getStridesAndOffset(strides, offset)))
    return op->emitError(
        "strided MPI needs a ranked host buffer with 64-bit indices");
  auto transfer = getTransferType(op, type.getElementType(), converter);
  if (failed(transfer))
    return failure();
  Location loc = op->getLoc();
  auto slot = allocateOutParam(loc, rewriter, descriptor.getType());
  rewriter.create<LLVM::StoreOp>(loc, descriptor, slot.ptr);
  Value width = rewriter.create<LLVM::ConstantOp>(
      loc, rewriter.getI64Type(), transfer->getIntOrFloatBitWidth() / 8);
  Value rank = rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI32Type(),
                                                 type.getRank());
  Value direction = rewriter.create<LLVM::ConstantOp>(
      loc, rewriter.getI32Type(), receive ? 1 : 0);
  Value datatype = traits.getDataType(loc, rewriter, *transfer);
  replaceWithMPICall(
      op, rewriter, "dhir_comm_strided",
      {slot.ptr, rank, width, datatype, peer, tag, comm, direction});
  releaseOutParam(loc, rewriter, slot);
  return success();
}

struct SendOpLowering : public MPIOpLowering<mpi::SendOp> {
  using MPIOpLowering::MPIOpLowering;

  LogicalResult
  matchAndRewrite(mpi::SendOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = op.getRef().getType();
    auto *traits = getTraits(op);
    if (!traits)
      return failure();
    Location loc = op.getLoc();
    auto moduleOp = op->getParentOfType<ModuleOp>();
    Value comm = traits->castComm(loc, rewriter, adaptor.getComm());
    if (op->hasAttrOfType<UnitAttr>("dhir.strided") &&
        getContiguity(type) != Contiguity::Contiguous)
      return lowerStridedTransfer(op, rewriter, *getTypeConverter(), *traits,
                                  type, adaptor.getRef(), adaptor.getDest(),
                                  adaptor.getTag(), comm, false);
    auto transferType = checkMPIBuffer(op, type, *getTypeConverter());
    if (failed(transferType))
      return failure();
    auto *mpiTraits = traits;
    MPIBuffer buf =
        getMPIBuffer(loc, rewriter, *getTypeConverter(), moduleOp, comm,
                     op.getRef(), adaptor.getRef(), "mpi.send buffer");
    Value dataType = mpiTraits->getDataType(loc, rewriter, *transferType);

    // int MPI_Send(const void *buf, int count, MPI_Datatype datatype, int dest,
    //              int tag, MPI_Comm comm)
    replaceWithMPICall(op, rewriter, "MPI_Send",
                       {buf.ptr, buf.count, dataType, adaptor.getDest(),
                        adaptor.getTag(), comm});
    return success();
  }
};

//===----------------------------------------------------------------------===//
// RecvOpLowering
//===----------------------------------------------------------------------===//

struct RecvOpLowering : public MPIOpLowering<mpi::RecvOp> {
  using MPIOpLowering::MPIOpLowering;

  LogicalResult
  matchAndRewrite(mpi::RecvOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = op.getRef().getType();
    auto *traits = getTraits(op);
    if (!traits)
      return failure();
    Location loc = op.getLoc();
    auto moduleOp = op->getParentOfType<ModuleOp>();
    Value comm = traits->castComm(loc, rewriter, adaptor.getComm());
    if (op->hasAttrOfType<UnitAttr>("dhir.strided") &&
        getContiguity(type) != Contiguity::Contiguous)
      return lowerStridedTransfer(op, rewriter, *getTypeConverter(), *traits,
                                  type, adaptor.getRef(), adaptor.getSource(),
                                  adaptor.getTag(), comm, true);
    auto transferType = checkMPIBuffer(op, type, *getTypeConverter());
    if (failed(transferType))
      return failure();
    auto *mpiTraits = traits;
    MPIBuffer buf =
        getMPIBuffer(loc, rewriter, *getTypeConverter(), moduleOp, comm,
                     op.getRef(), adaptor.getRef(), "mpi.recv buffer");
    Value dataType = mpiTraits->getDataType(loc, rewriter, *transferType);
    Value statusIgnore =
        createPtrConstant(loc, rewriter, mpiTraits->getStatusIgnore());

    // int MPI_Recv(void *buf, int count, MPI_Datatype datatype, int source,
    //              int tag, MPI_Comm comm, MPI_Status *status)
    replaceWithMPICall(op, rewriter, "MPI_Recv",
                       {buf.ptr, buf.count, dataType, adaptor.getSource(),
                        adaptor.getTag(), comm, statusIgnore});
    return success();
  }
};

//===----------------------------------------------------------------------===//
// AllReduceOpLowering
//===----------------------------------------------------------------------===//

struct AllReduceOpLowering : public MPIOpLowering<mpi::AllReduceOp> {
  using MPIOpLowering::MPIOpLowering;

  LogicalResult
  matchAndRewrite(mpi::AllReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // The same memref as both buffers becomes an in-place reduction.
    bool inPlace = op.getSendbuf() == op.getRecvbuf();
    FailureOr<Type> transferType = checkCollectiveBuffers(
        op, op.getSendbuf(), op.getRecvbuf(), CountRelation::Equal,
        /*allowSameBuffer=*/true, *getTypeConverter());
    if (failed(transferType) ||
        failed(checkReduction(op, op.getSendbuf().getType().getElementType(),
                              op.getOp())))
      return failure();

    Location loc = op.getLoc();
    auto moduleOp = op->getParentOfType<ModuleOp>();
    MPIImplTraits *mpiTraits = getTraits(op);
    if (!mpiTraits)
      return failure();
    Value comm = mpiTraits->castComm(loc, rewriter, adaptor.getComm());
    MPIBuffer recv = getMPIBuffer(loc, rewriter, *getTypeConverter(), moduleOp,
                                  comm, op.getRecvbuf(), adaptor.getRecvbuf(),
                                  "mpi.allreduce receive buffer");
    MPIBuffer send =
        inPlace ? recv
                : getMPIBuffer(loc, rewriter, *getTypeConverter(), moduleOp,
                               comm, op.getSendbuf(), adaptor.getSendbuf(),
                               "mpi.allreduce send buffer");
    Value sendPtr = send.ptr;
    if (inPlace)
      sendPtr = createPtrConstant(
          loc, rewriter, reinterpret_cast<intptr_t>(mpiTraits->getInPlace()));
    Value dataType = mpiTraits->getDataType(loc, rewriter, *transferType);
    Value mpiOp = mpiTraits->getMPIOp(loc, rewriter, op.getOp());
    // MPI writes the send count into recvbuf; static shapes were checked above.
    if (!inPlace && !(op.getSendbuf().getType().hasStaticShape() &&
                      op.getRecvbuf().getType().hasStaticShape()))
      emitCountCheck(loc, rewriter, moduleOp, comm, "__dhir_mpi_allreduce_what",
                     "mpi.allreduce receive buffer must have as many elements "
                     "as the send buffer",
                     recv.count64, send.count64, /*perProcess=*/false);

    // int MPI_Allreduce(const void *sendbuf, void *recvbuf, int count,
    //                   MPI_Datatype datatype, MPI_Op op, MPI_Comm comm)
    replaceWithMPICall(op, rewriter, "MPI_Allreduce",
                       {sendPtr, recv.ptr, send.count, dataType, mpiOp, comm});
    return success();
  }
};

//===----------------------------------------------------------------------===//
// AllGatherOpLowering
//===----------------------------------------------------------------------===//

struct AllGatherOpLowering : public MPIOpLowering<mpi::AllGatherOp> {
  using MPIOpLowering::MPIOpLowering;

  LogicalResult
  matchAndRewrite(mpi::AllGatherOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<Type> transferType = checkCollectiveBuffers(
        op, op.getSendbuf(), op.getRecvbuf(), CountRelation::RecvHoldsBlocks,
        /*allowSameBuffer=*/false, *getTypeConverter());
    if (failed(transferType))
      return failure();

    Location loc = op.getLoc();
    auto moduleOp = op->getParentOfType<ModuleOp>();
    MPIImplTraits *mpiTraits = getTraits(op);
    if (!mpiTraits)
      return failure();
    Value comm = mpiTraits->castComm(loc, rewriter, adaptor.getComm());
    MPIBuffer send = getMPIBuffer(loc, rewriter, *getTypeConverter(), moduleOp,
                                  comm, op.getSendbuf(), adaptor.getSendbuf(),
                                  "mpi.allgather send buffer");
    MPIBuffer recv = getMPIBuffer(loc, rewriter, *getTypeConverter(), moduleOp,
                                  comm, op.getRecvbuf(), adaptor.getRecvbuf(),
                                  "mpi.allgather receive buffer");
    Value dataType = mpiTraits->getDataType(loc, rewriter, *transferType);
    emitCountCheck(loc, rewriter, moduleOp, comm, "__dhir_mpi_allgather_what",
                   "mpi.allgather receive buffer must hold one send buffer per "
                   "process",
                   recv.count64, send.count64, /*perProcess=*/true);

    // int MPI_Allgather(const void *sendbuf, int sendcount,
    //                   MPI_Datatype sendtype, void *recvbuf, int recvcount,
    //                   MPI_Datatype recvtype, MPI_Comm comm)
    // recvcount is the count received from each process: the send count.
    replaceWithMPICall(
        op, rewriter, "MPI_Allgather",
        {send.ptr, send.count, dataType, recv.ptr, send.count, dataType, comm});
    return success();
  }
};

//===----------------------------------------------------------------------===//
// ReduceScatterBlockOpLowering
//===----------------------------------------------------------------------===//

struct ReduceScatterBlockOpLowering
    : public MPIOpLowering<mpi::ReduceScatterBlockOp> {
  using MPIOpLowering::MPIOpLowering;

  LogicalResult
  matchAndRewrite(mpi::ReduceScatterBlockOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<Type> transferType = checkCollectiveBuffers(
        op, op.getSendbuf(), op.getRecvbuf(), CountRelation::SendHoldsBlocks,
        /*allowSameBuffer=*/false, *getTypeConverter());
    if (failed(transferType) ||
        failed(checkReduction(op, op.getSendbuf().getType().getElementType(),
                              op.getOp())))
      return failure();

    Location loc = op.getLoc();
    auto moduleOp = op->getParentOfType<ModuleOp>();
    MPIImplTraits *mpiTraits = getTraits(op);
    if (!mpiTraits)
      return failure();
    Value comm = mpiTraits->castComm(loc, rewriter, adaptor.getComm());
    MPIBuffer send = getMPIBuffer(loc, rewriter, *getTypeConverter(), moduleOp,
                                  comm, op.getSendbuf(), adaptor.getSendbuf(),
                                  "mpi.reduce_scatter_block send buffer");
    MPIBuffer recv = getMPIBuffer(loc, rewriter, *getTypeConverter(), moduleOp,
                                  comm, op.getRecvbuf(), adaptor.getRecvbuf(),
                                  "mpi.reduce_scatter_block receive buffer");
    Value dataType = mpiTraits->getDataType(loc, rewriter, *transferType);
    Value mpiOp = mpiTraits->getMPIOp(loc, rewriter, op.getOp());
    emitCountCheck(loc, rewriter, moduleOp, comm,
                   "__dhir_mpi_reduce_scatter_block_what",
                   "mpi.reduce_scatter_block send buffer must hold one receive "
                   "buffer per process",
                   send.count64, recv.count64, /*perProcess=*/true);

    // int MPI_Reduce_scatter_block(const void *sendbuf, void *recvbuf,
    //                              int recvcount, MPI_Datatype datatype,
    //                              MPI_Op op, MPI_Comm comm)
    replaceWithMPICall(op, rewriter, "MPI_Reduce_scatter_block",
                       {send.ptr, recv.ptr, recv.count, dataType, mpiOp, comm});
    return success();
  }
};

//===----------------------------------------------------------------------===//
// ConvertToLLVMPatternInterface implementation
//===----------------------------------------------------------------------===//

/// Implement the interface to convert Func to LLVM.
struct FuncToLLVMDialectInterface : public ConvertToLLVMPatternInterface {
  explicit FuncToLLVMDialectInterface(Dialect *dialect)
      : ConvertToLLVMPatternInterface(dialect) {}
  /// Hook for derived dialect interface to provide conversion patterns
  /// and mark dialect legal for the conversion target.
  void populateConvertToLLVMConversionPatterns(
      ConversionTarget &target, LLVMTypeConverter &typeConverter,
      RewritePatternSet &patterns) const final {
    mpi::populateMPIToLLVMConversionPatterns(typeConverter, patterns);
  }
};
} // namespace

//===----------------------------------------------------------------------===//
// Pattern Population
//===----------------------------------------------------------------------===//

void mpi::populateMPIToLLVMConversionPatterns(LLVMTypeConverter &converter,
                                              RewritePatternSet &patterns) {
  // Using i64 as a portable, intermediate type for !mpi.comm.
  // It would be nicer to somehow get the right type directly, but DLTI is not
  // available here.
  converter.addConversion([](mpi::CommType type) {
    return IntegerType::get(type.getContext(), 64);
  });
  patterns.add<FinalizeOpLowering, InitOpLowering>(converter);
  // An lvalue: add() passes its arguments to each pattern's constructor.
  auto resolver = std::make_shared<MPIImplResolver>();
  patterns.add<CommRankOpLowering, CommSplitOpLowering, CommWorldOpLowering,
               SendOpLowering, RecvOpLowering, AllReduceOpLowering,
               AllGatherOpLowering, ReduceScatterBlockOpLowering,
               CommSizeOpLowering, BarrierOpLowering>(converter, resolver);
}

void mpi::registerConvertMPIToLLVMInterface(DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, mpi::MPIDialect *dialect) {
    dialect->addInterfaces<FuncToLLVMDialectInterface>();
  });
}